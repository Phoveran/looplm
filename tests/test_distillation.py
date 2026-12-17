"""Exercise loss denominator, shifted targets and tensor padding on mixed length microbatches."""
from types import SimpleNamespace

import numpy as np
import torch

from progen_loop.distillation import kd_loss_sum
from progen_loop.training import TrainingConfig, _train_step


def test_kd_accumulated_gradient_matches_sequencewise_oracle():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.randn(9,9)/4)
        def forward(self, tokens, **kwargs):
            return SimpleNamespace(logits=self.table[tokens])
    seqs=[torch.tensor(s) for s in ([3,6,8,4],[3,7,4],[3,5,8,7,4])]
    torch.manual_seed(8)
    student=Model()
    initial=student.table.detach().clone().requires_grad_()
    teacher=[np.arange((len(s)-2)*9,dtype=np.float32).reshape(len(s)-2,9)/7 for s in seqs]
    temp=2.
    ce=[]; soft=[]
    for s,t in zip(seqs,teacher):
        tgt=s[1:]
        log=initial[s[:-1]].log_softmax(-1)
        ce.extend(-log[torch.arange(len(tgt)),tgt])
        p=torch.tensor(t/temp).softmax(-1)
        q=(initial[s[:-2]]/temp).log_softmax(-1)
        soft.extend((p*(p.log()-q)).sum(-1))
    expected=.5*torch.stack(ce).mean()+.5*temp**2*torch.stack(soft).mean()
    expected.backward()
    opt=torch.optim.SGD(student.parameters(),lr=.1)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    cfg=TrainingConfig("fixed1",microbatch=2,accumulation=2,bf16=False,clip_norm=1e4)
    record=_train_step(student,opt,schedule,seqs,[0,1,2],cfg,1,0,torch.device("cpu"),teacher=teacher)
    torch.testing.assert_close(student.table.detach(),initial.detach()-.1*initial.grad,atol=1e-6,rtol=0)
    assert abs(record["objective_mean"]-expected.item())<1e-6
    assert (record["target_tokens"],record["residue_tokens"])==(9,6)


def test_kd_uses_complete_vocab_and_no_end_target():
    actual=torch.randn(2,4,9,requires_grad=True)
    teacher=torch.cat([actual[0,:2],actual[1,:1]]).detach().clone()
    teacher[:,0]+=1
    kl=kd_loss_sum(actual,[2,1],teacher,2.)
    kl.backward()
    assert kl.item()>0
    assert actual.grad[0,:2,0].abs().sum()>0
    assert not actual.grad[0,2:].any() and not actual.grad[1,1:].any()
