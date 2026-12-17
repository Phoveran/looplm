"""Replay just the first formal curriculum k=2 update in a separate run directory."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import sys
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/reproducibility/formal-v01/resume-step-1241.json"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def replay(gpu):
    import torch
    import yaml
    from tokenizers import Tokenizer
    from progen_loop.__main__ import read_split
    from progen_loop.model import ProGenLoop
    from progen_loop.training import TrainingConfig, train

    plan = json.loads(Path("runs/formal-matrix-v01/plan.json").read_text())
    config_path = Path("runs/formal-matrix-v01/config.yaml")
    assert digest(config_path) == plan["config_sha256"]
    config = yaml.safe_load(config_path.read_text())
    base = Path(config["checkpoint"])
    split = Path(config["split_dir"])
    tokenizer = Path(config["tokenizer"])
    paths = [base / "pytorch_model.bin", tokenizer, split / "manifest.tsv", split / "train.fasta"]
    hashes = {str(path): digest(path) for path in paths}
    assert all(sha == plan["inputs_sha256"][name] for name, sha in hashes.items())
    for module in ("training", "resume", "metrics", "model"):
        code = f"progen_loop/{module}.py"
        assert digest(Path(code)) == plan["code_sha256"][code]

    source = Path("runs/curriculum/42")
    identity = json.loads((source / "run.json").read_text())
    key = "|".join(hashes.values())
    assert key == identity["base_and_data"]
    cfg = TrainingConfig(schedule="curriculum", seed=42, **config["training"])
    assert vars(cfg) == identity["training"] and identity["pad_id"] == 0
    step_log = source / "steps.jsonl"
    with step_log.open() as stream:
        original, = [row for line in stream if (row := json.loads(line))["global_step"] == 1241]

    records = read_split(split, "train", Tokenizer.from_file(str(tokenizer)))
    after = source / "checkpoints/switch-after.pt"
    before = source / "checkpoints/epoch-02.pt"

    def load_checkpoint(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    previous, switch = load_checkpoint(before), load_checkpoint(after)
    cursor = switch["cursor"]
    assert (previous["cursor"]["epoch"], previous["cursor"]["global_step"],
            previous["cursor"]["next_sample"]) == (1, 1240, len(records))
    assert (cursor["epoch"], cursor["global_step"], cursor["next_sample"]) == (2, 1240, 0)
    sampler = torch.Generator().set_state(previous["sampler"])
    order = torch.randperm(len(records), generator=sampler)
    assert torch.equal(order, cursor["order"])
    assert torch.equal(sampler.get_state(), switch["sampler"])
    batch_size = cfg.microbatch * cfg.accumulation
    indices = order[:batch_size].tolist()
    id_digest = hashlib.sha256("".join(records[i][0] + "\n" for i in indices).encode()).hexdigest()
    targets = sum(len(records[i][2]) - 1 for i in indices)
    del previous, switch

    sys.path.insert(0, str(ROOT / config["upstream"]))
    from models.progen.modeling_progen import ProGenForCausalLM

    def model():
        return ProGenLoop(ProGenForCausalLM.from_pretrained(base, local_files_only=True))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="replay-", dir=OUTPUT.parent) as tmp:
        dest = Path(tmp)
        end = train(model, [row[2] for row in records], config=cfg, run_dir=dest,
                    run_key=key, device="cuda", pad_id=0, resume_from=after, stop_after_steps=1241)
        assert end["global_step"] == 1241 and not end["completed"]
        computed = json.loads((dest / "steps.jsonl").read_text())
        saved = load_checkpoint(Path(end["checkpoint"]))
        assert saved["cursor"]["global_step"] == 1241
        assert saved["cursor"]["next_sample"] == batch_size
        assert torch.equal(saved["cursor"]["order"], order)
        assert saved["scheduler"]["last_epoch"] == 1241
    fields = ("epoch", "global_step", "next_sample", "k_train", "sequences", "residue_tokens",
              "target_tokens", "learning_rate", "loss_sum")
    equal = {key: computed[key] == original[key] for key in fields}
    assert targets == original["target_tokens"]
    delta = computed["loss_sum"] - original["loss_sum"]
    return {
        "comparison": "Formal curriculum seed 42, first optimizer step after the depth switch",
        "host": socket.gethostname(), "utc": datetime.now(timezone.utc).isoformat(), "gpu_uuid": gpu,
        "gpu_model": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
        "python": sys.executable, "environment_prefix": str(Path(sys.prefix).resolve()),
        "config_sha256": digest(config_path),
        "inputs_sha256": hashes, "checkpoint_and_log_sha256": {str(p): digest(p) for p in (before, after, step_log)},
        "expected_from_original_step_log": {k: original[k] for k in fields},
        "actual_replay": {k: computed[k] for k in fields}, "exact_match_by_field": equal,
        "all_fields_match_exactly": all(equal.values()), "loss_sum_delta": delta,
        "per_target_loss_delta": delta / targets,
        "batch_order_check": {
            "source": "Regenerated epoch 3 permutation from the epoch-02.pt sampler, matched the entire switch-after.pt and replay output orders. The original step log records counts, LR and summed loss; it has no per-accession IDs.",
            "zero_based_train_indices": indices, "accessions_sha256_lf_terminated": id_digest,
            "reconstructed_target_tokens": targets, "step_log_target_tokens": original["target_tokens"]},
    }


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
    for index, gpu in queue["idle_devices"]().items():
        with queue["claim"](queue["OUT"] / "locks" / f"device-{gpu}.lock") as lock:
            if lock is None or queue["idle_devices"]().get(index) != gpu:
                continue
            os.environ.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                              TOKENIZERS_PARALLELISM="false")
            record = replay(gpu)
            with NamedTemporaryFile(mode="w", dir=OUTPUT.parent, delete=False) as tmp:
                json.dump(record, tmp, indent=2, allow_nan=False)
                tmp.write("\n")
            os.replace(tmp.name, OUTPUT)
            print(OUTPUT, record["all_fields_match_exactly"], record["loss_sum_delta"])
            return
    raise SystemExit("No idle A800 available")


if __name__ == "__main__":
    main()
