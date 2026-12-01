"""Finite CPU artificial interface qualification; all updated states discarded."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import time
import traceback

from study_io import BASE,identity,stamp,verify,write
from stem import Streaming,fold_self,make,sequence
from motion_transport_r74 import load_spatial
import torch


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.manual_seed(2802)
    out=BASE/'process/qualification001';out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False;checks={};losses=[]
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify(),
        CPU=True,GPU=False,shape=[1,5,3,32,40],seed=2802,real_pixels_read=False))
    try:
        original,provenance=load_spatial(0)
        x=torch.rand(1,5,3,32,40);target=torch.rand_like(x)
        plain,self_net,causal=[make(original,t) for t in (False,True,True)]
        with torch.no_grad():
            baseline=sequence(original,x,'plain')
            for mode,net in [('plain',plain),('self',self_net),('causal',causal)]:
                checks['initial_'+mode+'_max_error']=float((sequence(net,x,mode)-baseline).abs().max())
            causal.head.block1[0].weight[:,:6].normal_(0,1e-3)
            checks['self_fold_max_error']=float((sequence(causal,x,'self')-sequence(fold_self(causal),x,'plain')).abs().max())
            batch=sequence(causal,x,'causal');stream=Streaming(causal)
            online=torch.stack([stream.step(v) for v in x.unbind(1)],dim=1)
            checks['stream_max_error']=float((batch-online).abs().max())
            checks['state_bytes']=stream.state_bytes();assert checks['state_bytes']==6*32*40*4
            changed=x.clone();changed[:,4]=1-changed[:,4]
            checks['future_prefix_max_error']=float((sequence(causal,changed,'causal')[:,:4]-batch[:,:4]).abs().max())
        for mode in ('self','causal'):
            z=x.clone().requires_grad_(True)
            value=sequence(causal,z,mode)[:,3].square().mean()
            grad=torch.autograd.grad(value,z)[0]
            checks[mode+'_past_input_gradient']=float(grad[:,:3].abs().sum())
            assert torch.isfinite(grad).all()
        assert checks['self_past_input_gradient']==0 and checks['causal_past_input_gradient']>0
        for mode in ('plain','self','causal'):
            net=make(original,mode!='plain');optim=torch.optim.Adam(net.parameters(),lr=1e-5)
            optim.zero_grad(set_to_none=True);prediction=sequence(net,x,mode)
            loss=(prediction-target).square().mean();loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            past=None if mode=='plain' else float(net.head.block1[0].weight.grad[:,:6].abs().sum())
            if past is not None:assert past>0
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optim.step()
            assert all(torch.isfinite(p).all() for p in net.parameters())
            losses.append(dict(mode=mode,loss=float(loss.detach()),past_tap_gradient=past,discarded=True))
        assert all(v<=2e-5 for k,v in checks.items() if k.endswith('max_error'))
        verify();assert not torch.cuda.is_initialized();normal=True
        write(out/'qualification.json',dict(at=stamp(),passed=True,checks=checks,updates=losses,
            discarded_optimizer_updates=3,retained_candidate_weights=False,source=provenance,
            test_is_not_quality_or_novelty_evidence=True))
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,real_pixels_read=False,GPU=False))
    print(dict(passed=True,checks=checks),flush=True)


if __name__=='__main__':main()
