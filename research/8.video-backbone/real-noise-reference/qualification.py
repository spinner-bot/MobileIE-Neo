"""Finite artificial CPU qualification; never reads real image assets."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import time
import traceback

from nr_io import BASE,identity,stamp,verify_preflight,write
from adapter import center,denoise,load_reference,reflected_indices
import torch


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.manual_seed(2801)
    out=BASE/'process/qualification001';out.mkdir(exist_ok=False)
    began=time.perf_counter();normal=False;calls=[];checks={};timings={}
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify_preflight(),
        CPU_threads=2,FP32=True,seed=2801,real_pixels_read=False,GPU=False,training=False))
    try:
        net,inference,weight=load_reference()
        before={k:v.clone() for k,v in net.named_buffers()}
        hook=net.register_forward_pre_hook(lambda m,args:calls.append(list(args[0].shape)))
        with torch.inference_mode():
            x=torch.rand(6,3,64,96)
            started=time.perf_counter();actual=denoise(net,inference,x)
            timings['64x96_six_centers_seconds']=time.perf_counter()-started
            expected=inference.denoise_sequence(net,x)
            checks['original_sequence_max_error']=float((actual-expected).abs().max())
            repeated=center(net,inference,x,2,'self')
            manual=inference.tiled_forward_center_frame(net,x[2].repeat(5,1,1)[None])[0]
            checks['repeated_center_max_error']=float((repeated-manual).abs().max())
            odd=torch.rand(6,3,66,94);started=time.perf_counter()
            odd_result=denoise(net,inference,odd)
            timings['66x94_six_centers_seconds']=time.perf_counter()-started
            checks['odd_shape']=list(odd_result.shape)
            checks['finite_clipped']=all(bool(torch.isfinite(v).all() and (v>=0).all() and (v<=1).all())
                for v in (actual,expected,repeated,odd_result))
            changed=x.clone();changed[5]=1-changed[5]
            changed_result=denoise(net,inference,changed)
            checks['outside_two_future_horizon_max_error']=float((actual[:3]-changed_result[:3]).abs().max())
            again=denoise(net,inference,x)
            checks['independent_sequence_reset_max_error']=float((actual-again).abs().max())
        hook.remove()
        checks['all_buffers_unchanged']=all(torch.equal(v,before[k]) for k,v in net.named_buffers())
        checks['eval_no_grad']=not net.training and all(not p.requires_grad and p.grad is None for p in net.parameters())
        checks['reflection_endpoints']=[reflected_indices(t,6) for t in (0,1,4,5)]
        assert all(checks[k]<=2e-6 for k in checks if k.endswith('max_error'))
        assert checks['odd_shape']==[6,3,66,94] and checks['finite_clipped']
        assert checks['all_buffers_unchanged'] and checks['eval_no_grad']
        assert len(calls)==32*4,(len(calls),calls)
        verify_preflight();assert not torch.cuda.is_initialized()
        write(out/'qualification.json',dict(at=stamp(),checks=checks,timings=timings,passed=True,
            parameters=643236,center_outputs=32,actual_quadrant_network_forwards=len(calls),
            original_weight=weight,shapes=calls,CPU_timing_is_not_deployment_latency=True))
        normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,actual_quadrant_network_forwards=len(calls),GPU=False,
            optimization_updates=0,real_pixels_read=False))
    print(dict(at=stamp(),passed=normal,checks=checks,timings=timings),flush=True)


if __name__=='__main__':main()
