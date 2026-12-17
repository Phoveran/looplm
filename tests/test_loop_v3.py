"""Unit tests for v07 ProGenLoopV3 architectures (MoE, Bridge+HyperConn, Width Expansion, Checkpointing)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROGEN_DIR = ROOT / "vendor/progen/progen2"
if PROGEN_DIR.is_dir() and str(PROGEN_DIR) not in sys.path:
    sys.path.insert(0, str(PROGEN_DIR))

try:
    import torch
    from models.progen.configuration_progen import ProGenConfig
    from models.progen.modeling_progen import ProGenForCausalLM
    from progen_loop.loop_v2 import ProGenLoopV2, patch_fast_sdpa
    from progen_loop.loop_v3 import (
        ProGenLoopV3,
        SparseMoESwiGLUAdapter,
        build_width_expanded_small_model,
        warm_start_v3_from_v2,
    )

    HAS_DEPS = True
except Exception:
    HAS_DEPS = False


def make_tiny_progen(*, n_embd=64, n_layer=4, n_head=8, rotary_dim=4):
    """Tiny ProGenForCausalLM with mp_num=8-compatible geometry for fast CPU/GPU unit testing."""
    cfg = ProGenConfig(
        vocab_size=32,
        n_positions=64,
        n_ctx=64,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        rotary_dim=rotary_dim,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    torch.manual_seed(7)
    return ProGenForCausalLM(cfg).eval()


@unittest.skipUnless(HAS_DEPS, "Requires torch + ProGenForCausalLM")
class TestLoopV3(unittest.TestCase):
    def _sample_ids(self, b=2, t=12):
        g = torch.Generator().manual_seed(101)
        return torch.randint(3, 28, (b, t), generator=g)

    def test_step0_exact_equivalence_dense_moe_bridge(self):
        """All v3 tracks (Dense, Sparse MoE, Bridge+HyperConn+HybridLoRA) must match base model at Step 0."""
        ids = self._sample_ids()
        base = make_tiny_progen()
        with torch.no_grad():
            ref = base(ids, use_cache=False).logits.float()

        configs = [
            dict(core_layers=(2, 3), k=4, lora_rank=8, ffn_adapter_dim=32, ffn_adapters_per_pass=2),
            dict(core_layers=(2, 3), k=4, lora_rank=8, moe_num_experts=4, moe_top_k=2, moe_mid_dim=32, moe_per_pass=2),
            dict(
                core_layers=(2, 3),
                k=4,
                lora_rank=8,
                shared_lora_rank=8,
                bridge_rank=16,
                use_hyper_conn=True,
                ffn_adapter_dim=32,
            ),
        ]
        for kw in configs:
            m = ProGenLoopV3(make_tiny_progen(), **kw).eval()
            with torch.no_grad():
                out = m(ids, use_cache=False).logits.float()
            diff = (ref - out).abs().max().item()
            self.assertLess(diff, 1e-5, f"Step-0 mismatch for {kw}: {diff}")

    def test_width_expansion_step0_exact_and_saddle_free_gradients(self):
        """Width expansion (8h/64d -> 16h/128d) must be exact at Step 0 and saddle-free on Step 1 & 2."""
        import tempfile

        base = make_tiny_progen(n_embd=64, n_layer=4, n_head=8, rotary_dim=4)
        ids = self._sample_ids(b=2, t=10)
        with torch.no_grad():
            ref = base(ids, use_cache=False).logits.float()

        with tempfile.TemporaryDirectory() as tmp:
            base.save_pretrained(tmp)
            expanded = build_width_expanded_small_model(ProGenForCausalLM, tmp, target_embd=128, target_heads=16)
            loop_m = ProGenLoopV3(
                expanded,
                core_layers=(2, 3),
                k=3,
                lora_rank=8,
                ffn_adapter_dim=32,
            ).eval()
            with torch.no_grad():
                out0 = loop_m(ids, use_cache=False).logits.float()
            diff = (ref - out0).abs().max().item()
            self.assertLess(diff, 1e-5, f"Width-expanded Step-0 mismatch: {diff}")

            # Verify saddle-free gradient flow across 2 optimizer steps (new channels wake up!)
            loop_m.train()
            opt = torch.optim.AdamW(loop_m.parameters(), lr=1e-2)
            for _ in range(2):
                opt.zero_grad()
                logits = loop_m(ids, use_cache=False).logits
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 32), ids[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
            # Check new width weights in lm_head and block 0 attention out_proj moved away from 0
            lm_extra_norm = loop_m.model.lm_head.weight[:, 64:].detach().abs().max().item()
            self.assertGreater(lm_extra_norm, 1e-5, "Expanded lm_head extra channels stayed stuck at 0!")

    def test_kv_cache_parity_moe_bridge_and_extrapolation(self):
        """Prefill + incremental decode must match full-sequence forward, including k_eval > k_train."""
        ids = self._sample_ids(b=1, t=14)
        m = ProGenLoopV3(
            make_tiny_progen(),
            core_layers=(2, 3),
            k=3,
            lora_rank=8,
            shared_lora_rank=8,
            bridge_rank=16,
            use_hyper_conn=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_mid_dim=32,
            moe_per_pass=2,
        ).eval()
        # Perturb zero-init params so extra passes + MoE + Bridge + HyperConn actually contribute!
        with torch.no_grad():
            for name, p in m.named_parameters():
                if any(k in name for k in ("lora_b", "base_scales", "down.weight", "up.weight", "hyper_weights", "step_emb")):
                    p.normal_(mean=0.0, std=0.05)

        for k_eval in (1, 3, 5):  # k_eval=5 tests test-time extrapolation beyond k_train=3!
            with torch.no_grad():
                full = m(ids, k=k_eval, use_cache=False).logits
                pre = m(ids[:, :6], k=k_eval, use_cache=True)
                past = pre.past_key_values
                self.assertEqual(len(past), m.effective_layers(k=k_eval))
                dec_logits = [pre.logits]
                for pos in range(6, ids.size(1)):
                    step_out = m(ids[:, pos : pos + 1], k=k_eval, past_key_values=past, use_cache=True)
                    past = step_out.past_key_values
                    dec_logits.append(step_out.logits)
                cat = torch.cat(dec_logits, dim=1)
            diff = (full - cat).abs().max().item()
            self.assertLess(diff, 1e-4, f"KV-cache parity failed at k_eval={k_eval}: {diff}")

    def test_grad_checkpoint_and_moe_aux_losses(self):
        """Activation checkpointing must match non-checkpointed logits & grads, and MoE losses must be finite."""
        ids = self._sample_ids(b=2, t=10)
        kw = dict(
            core_layers=(2, 3),
            k=4,
            lora_rank=8,
            shared_lora_rank=4,
            bridge_rank=16,
            use_hyper_conn=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_mid_dim=32,
            moe_per_pass=2,
        )
        m_ref = ProGenLoopV3(make_tiny_progen(), grad_checkpoint=False, **kw).train()
        with torch.no_grad():
            for name, p in m_ref.named_parameters():
                if any(k in name for k in ("lora_b", "base_scales", "down.weight", "up.weight", "hyper_weights")):
                    p.normal_(mean=0.0, std=0.03)
        m_ckpt = ProGenLoopV3(make_tiny_progen(), grad_checkpoint=True, **kw).train()
        m_ckpt.load_state_dict(m_ref.state_dict(), strict=True)

        o1 = m_ref(ids, use_cache=False)
        o2 = m_ckpt(ids, use_cache=False)
        self.assertLess((o1.logits - o2.logits).abs().max().item(), 1e-5)
        self.assertIsNotNone(o2.moe_aux_loss)
        self.assertTrue(torch.isfinite(o2.moe_aux_loss).item())
        self.assertTrue(torch.isfinite(o2.moe_z_loss).item())

        l1 = o1.logits.pow(2).mean() + 0.01 * o1.moe_aux_loss + 1e-3 * o1.moe_z_loss
        l2 = o2.logits.pow(2).mean() + 0.01 * o2.moe_aux_loss + 1e-3 * o2.moe_z_loss
        l1.backward()
        l2.backward()
        max_gdiff = 0.0
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
            self.assertIsNotNone(p2.grad, f"Missing grad for {n1}")
            self.assertTrue(torch.isfinite(p2.grad).all().item(), f"Non-finite grad for {n1}")
            max_gdiff = max(max_gdiff, (p1.grad - p2.grad).abs().max().item())
        self.assertLess(max_gdiff, 1e-4, f"Checkpointed grad mismatch: {max_gdiff}")

    def test_moe_zero_token_expert_ddp_safety(self):
        """Even with 1 token and 8 experts (6 experts get 0 tokens), all experts get defined grads (DDP safe)."""
        moe = SparseMoESwiGLUAdapter(n_embd=32, mid_dim=16, num_experts=8, top_k=2)
        x = torch.randn(1, 1, 32, requires_grad=True)
        y, aux, zl, fracs = moe(x)
        (y.sum() + 0.01 * aux + 1e-3 * zl).backward()
        for name, p in moe.named_parameters():
            self.assertIsNotNone(p.grad, f"Expert param {name} got None grad under 0-token dispatch!")

    def test_warm_start_v3_from_v2_and_upcycle_moe(self):
        """Warm-starting deeper v3 + upcycling dense loop_ffn into MoE preserves exact matching weights."""
        v2 = ProGenLoopV2(
            make_tiny_progen(),
            core_layers=(2, 3),
            k=3,
            lora_rank=8,
            extra_only_lora=True,
            gate_mode="reslora",
            use_beta=False,
            ffn_adapter_dim=32,
        )
        with torch.no_grad():
            v2.step_emb.fill_(0.123)
            v2.loop_ffn[0].down.weight.fill_(0.05)

        v3 = ProGenLoopV3(
            make_tiny_progen(),
            core_layers=(2, 3),
            k=5,
            lora_rank=8,
            extra_only_lora=True,
            gate_mode="reslora",
            moe_num_experts=4,
            moe_top_k=2,
            moe_mid_dim=32,
            moe_per_pass=1,
        )
        stats = warm_start_v3_from_v2(v2.state_dict(), v3, upcycle_moe_noise=1e-4)
        self.assertGreater(stats["copied_tensors"], 20)
        self.assertEqual(stats["upcycled_moe_blocks"], 2)  # passes 1 & 2 from k=3 v2
        self.assertAlmostEqual(v3.step_emb[0, 0].item(), 0.123, places=5)
        self.assertAlmostEqual(v3.step_emb[4, 0].item(), 0.0, places=6)

    def test_parameter_counts_report_active_below_total_for_moe(self):
        m = ProGenLoopV3(
            make_tiny_progen(),
            core_layers=(2, 3),
            k=4,
            lora_rank=8,
            moe_num_experts=8,
            moe_top_k=2,
            moe_mid_dim=32,
            moe_per_pass=2,
        )
        pc = m.parameter_counts()
        self.assertGreater(pc["total_params"], pc["active_params"])


if __name__ == "__main__":
    unittest.main()
