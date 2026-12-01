"""One artificial qualification, all six NLL updates discarded."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import time
import traceback

from cf_io import BASE,identity,stamp,unit,verify,write
from cf_core import FeatureModel,Streaming,clean_label,marginal_nll
from motion_transport_r74 import load_spatial
import torch


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.manual_seed(2805)
    out=BASE/'process/qualification001';out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False;checks={};updates=[]
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('qualification'),
        shape=[1,4,3,32,40],real_pixels=False,GPU=False))
    try:
        original,source=load_spatial(0);scale=unit(0)
        target=torch.rand(1,4,3,32,40)
        mu=target.pow(2.2)*.35
        low=((torch.poisson(mu*20)/20+.008*torch.randn_like(mu)).clamp(0,1)*255).to(torch.uint8).float()/255
        with torch.no_grad():
            reference=original(low.flatten(0,1)).unflatten(0,(1,4))
            for moment in (False,True):
                net=FeatureModel(original,scale,moment)
                for route in ('current','temporal'):
                    checks[f'initial_{moment}_{route}_max_error']=float((net(low,route)-reference).abs().max())
                z=net.encode(low);mean,v=net.distribution(z,'temporal')
                checks['initial_variance_range']=[float(v.min()),float(v.max())]
        for route in ('current','temporal'):
            net=FeatureModel(original,scale);z=net.encode(low).detach();label=clean_label(net,target,'SYN')
            before={k:v.clone() for k,v in net.net.head.block1.state_dict().items()}
            try:clean_label(net,target,'ND')
            except ValueError:checks['ND_target_rejected']=True
            else:raise AssertionError('ND clean-low target was silently created')
            optimizer=torch.optim.Adam(net.predictor.parameters(),lr=1e-3)
            initial=None
            for step in range(3):
                optimizer.zero_grad(set_to_none=True);mean,v=net.distribution(z,route)
                loss=marginal_nll(mean,v,label);loss.backward()
                assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.predictor.parameters())
                upstream=float(sum(p.grad.abs().sum() for p in list(net.predictor.parameters())[:-2]))
                if step==0:initial=mean.detach().clone()
                if step==2:assert upstream>0
                torch.nn.utils.clip_grad_norm_(net.predictor.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                assert all(torch.isfinite(p).all() for p in net.parameters())
                updates.append(dict(route=route,step=step+1,NLL=float(loss.detach()),label_MSE=float((mean-label).square().mean().detach()),
                    upstream_gradient_sum=upstream,discarded=True))
            with torch.no_grad():
                current,v=net.distribution(z,route)
                checks[route+'_mean_response_after_three_updates']=float((current-initial).abs().max())
                assert checks[route+'_mean_response_after_three_updates']>0
                assert all(torch.equal(v,before[k]) for k,v in net.net.head.block1.state_dict().items())
        net=FeatureModel(original,scale,True)
        with torch.no_grad():net.predictor[-1].weight.normal_(0,1e-3)
        z=net.encode(low).detach().requires_grad_(True)
        for route in ('current','temporal'):
            m,v=net.distribution(z,route);value=net.decode(m,v)[:,2].square().mean()
            grad=torch.autograd.grad(value,z)[0]
            checks[route+'_past_feature_gradient']=float(grad[:,:2].abs().sum())
            assert torch.isfinite(grad).all()
        assert checks['current_past_feature_gradient']==0 and checks['temporal_past_feature_gradient']>0
        with torch.no_grad():
            batch=net(low);stream=Streaming(net)
            actual=torch.stack([stream.step(frame) for frame in low.unbind(1)],dim=1)
            checks['stream_max_error']=float((batch-actual).abs().max())
            checks['state_bytes']=stream.state_bytes();assert checks['state_bytes']==24*32*40*4
            stream.reset();again=torch.stack([stream.step(frame) for frame in low.unbind(1)],dim=1)
            checks['reset_max_error']=float((actual-again).abs().max())
            changed=low.clone();changed[:,3]=1-changed[:,3]
            checks['future_prefix_max_error']=float((net(changed)[:,:3]-batch[:,:3]).abs().max())
        assert all(v<=2e-5 for k,v in checks.items() if k.endswith('max_error'))
        verify('qualification');assert not torch.cuda.is_initialized();normal=True
        write(out/'qualification.json',dict(at=stamp(),passed=True,checks=checks,discarded_updates=updates,
            parameters_total=5983,parameters_joint_active=3751,source=source,unit=scale,
            six_updates_discarded=True,not_quality_or_calibration_evidence=True))
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,real_pixels=False))
    print(dict(passed=True,checks=checks),flush=True)


if __name__=='__main__':main()
