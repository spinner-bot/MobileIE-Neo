"""Finite artificial interface and learning qualification; all 12 updates discarded."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import copy
import time
import traceback
from tf_io import BASE,identity,read,stamp,unit,verify,write
from tf_core002 import FactorState,Streaming
from motion_transport_r74 import load_spatial
import cv2
import torch


def optim(model):
    return torch.optim.Adam([dict(params=model.base.parameters(),lr=1e-5),
        dict(params=[p for name,p in model.named_parameters() if not name.startswith('base.')],lr=1e-3)],
        betas=(.9,.999),eps=1e-8,weight_decay=0)


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    out=BASE/'process/qualification002';out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False;updates=[];checks={}
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('qualification002'),
        artificial=True,real_pixels=False,discarded_updates_planned=12,GPU=False))
    try:
        original,provenance=load_spatial(0);scale=unit(0)
        rng=torch.Generator().manual_seed(3150)
        target=torch.rand((1,4,3,32,40),generator=rng)
        clean=target.pow(2.2)*.35
        low=torch.poisson(clean*20,generator=rng)/20+torch.randn(clean.shape,generator=rng)*.008
        low=(low.clamp(0,1)*255).to(torch.uint8).float()/255
        torch.manual_seed(3160);first=FactorState(original,scale,'square');models={}
        with torch.no_grad():reference=original(low.flatten(0,1)).unflatten(0,(1,4))
        for kind in ('square','factor'):
            for route in ('current','causal'):
                net=copy.deepcopy(first);net.kind=kind;models[kind,route]=net
                with torch.no_grad():error=float((net(low,route)-reference).abs().max())
                checks[f'initial_{kind}_{route}_max_error']=error;assert error<=2e-5
                optimizer=optim(net)
                for step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    prediction=net(low,route);loss=(prediction-target).square().mean();assert torch.isfinite(loss)
                    loss.backward()
                    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
                    gradient={name:float(sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None))
                        for name,module in [('readout',net.readout),('candidate',net.candidate),('field',net.motion[-1]),('motion_upstream',net.motion[:-1])]}
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step();assert all(torch.isfinite(p).all() for p in net.parameters())
                    updates.append(dict(kind=kind,route=route,step=step+1,loss=float(loss.detach()),gradient=gradient,discarded=True))
                assert all(gradient[k]>0 for k in ('readout','candidate','field'))
                image=low.clone().requires_grad_();last=net(image,route)[:,-1].sum()
                grad=torch.autograd.grad(last,image)[0];past=float(grad[:,:-1].abs().sum())
                checks[f'{kind}_{route}_past_gradient']=past
                assert past>0 if route=='causal' else past==0
                with torch.no_grad():
                    delta,state=net.deltas(net.encode(low),route)
                    assert state.abs().max()<=1+1e-6
        net=models['factor','causal'].eval();stream=Streaming(net)
        with torch.no_grad():
            expected=net(low);actual=torch.stack([stream.step(f) for f in low.unbind(1)],dim=1)
            checks['stream_max_error']=float((expected-actual).abs().max());assert checks['stream_max_error']<=2e-5
            checks['state_bytes']=stream.state_bytes();assert checks['state_bytes']==2560
            checks['state_abs_max']=float(stream.state.abs().max());assert checks['state_abs_max']<=1+1e-6
            stream.reset();reset=stream.step(low[:,0]);checks['reset_max_error']=float((reset-expected[:,0]).abs().max())
            assert checks['reset_max_error']<=2e-5
            small=low[:,0,:,:24,:28];actual=stream.step(small);ref=net(small[:,None])[:,0]
            checks['shape_reset_max_error']=float((actual-ref).abs().max());assert checks['shape_reset_max_error']<=2e-5
            other=low.clone();other[:,-1]=0
            checks['future_prefix_max_error']=float((net(other)[:,:-1]-expected[:,:-1]).abs().max())
            assert checks['future_prefix_max_error']<=2e-5
            z=net.encode(low);delta,_=net.deltas(z)
            square=net.head_value(z.flatten(0,1),delta.flatten(0,1),'square')
            factor=net.head_value(z.flatten(0,1),delta.flatten(0,1),'factor')
            exact=(net.base.head.weight1*net.base.head.weight2)*delta.flatten(0,1).square()
            checks['head_difference_identity_max_error']=float((square-factor-exact).abs().max())
            assert checks['head_difference_identity_max_error']<=2e-5
        assert len(updates)==12;verify('qualification002');assert not torch.cuda.is_initialized();normal=True
        write(out/'qualification.json',dict(at=stamp(),passed=True,checks=checks,discarded_updates=updates,
            source=provenance,unit=scale,parameters=5193,no_qualification_state_inherited=True,
            not_quality_novelty_or_noise_calibration_evidence=True))
        print(dict(passed=True,checks=checks,discarded_updates=len(updates)),flush=True)
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc())
        write(out/'qualification.json',dict(at=stamp(),passed=False,checks=checks,discarded_updates=updates));raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,real_pixels=False,GPU=False,discarded_updates=len(updates)))


if __name__=='__main__':main()
