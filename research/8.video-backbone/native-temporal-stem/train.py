"""One bounded CPU native-temporal pilot; unique final, no partial score selection."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import time
import traceback

from study_io import BASE,append,cache,digest,identity,stamp,read,verify,write
from stem import make,sequence
from data import Pool8
from motion_transport_r74 import load_spatial
import cv2
import torch

MODES=('plain','self','causal')


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    assert read(BASE/'process/qualification001/qualification.json')['passed']
    out=BASE/'process/train001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('train001');assets.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False
    counts=dict(completed_seeds=0,common_steps=0,optimizer_updates=0,student_images=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('training'),
        modes=MODES,steps_per_mode_seed=512,model_seeds=[0,1],sampling_seed=1981,
        sample_steps=[32000,32511],GPU=False,wall_clock_cutoff=False,qualified_states_inherited=False))
    try:
        memory=next(int(r.split()[1]) for r in open('/proc/meminfo') if r.startswith('MemAvailable:'))
        assert memory>=8*1024**2
        import shutil
        assert shutil.disk_usage(assets).free>=2*1024**3
        pool=Pool8();write(out/'data.json',pool.info)
        for seed in (0,1):
            torch.manual_seed(2803+seed)
            original,provenance=load_spatial(seed);write(out/f'F0-seed{seed}.json',provenance)
            models={mode:make(original,mode!='plain').train() for mode in MODES}
            optimizers={mode:torch.optim.Adam(net.parameters(),lr=1e-5,betas=(.9,.999),eps=1e-8,weight_decay=0)
                for mode,net in models.items()}
            for step in range(512):
                low,target,meta=pool.batch(1981,32000+step)
                losses={}
                for mode in MODES:
                    net=models[mode];optim=optimizers[mode];optim.zero_grad(set_to_none=True)
                    predicted=sequence(net,low,mode)
                    loss=(predicted-target).square().mean()
                    if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss seed{seed}/{mode}/{step}')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    optim.step()
                    if not all(torch.isfinite(p).all() for p in net.parameters()):raise FloatingPointError('Nonfinite parameter')
                    losses[mode]=dict(MSE=float(loss.detach()),gradient_norm_before_clip=float(norm))
                    counts['optimizer_updates']+=1;counts['student_images']+=8
                counts['common_steps']+=1
                append(out/'training.jsonl',dict(seed=seed,step=step+1,source=meta,losses=losses))
                if (step+1)%32==0:
                    status=dict(at=stamp(),seed=seed,step=step+1,seconds=time.perf_counter()-began,**counts)
                    append(out/'progress.jsonl',status);print(status,flush=True)
            for mode,net in models.items():
                path=assets/f'seed{seed}-{mode}-final512.pt'
                torch.save(dict(seed=seed,mode=mode,step=512,state_dict=net.cpu().state_dict(),
                    source=provenance,source_freeze=verify('training')),path)
                append(out/'final-manifest.jsonl',dict(seed=seed,mode=mode,step=512,
                    path=str(path.relative_to(BASE.parents[2])),sha256=digest(path),bytes=path.stat().st_size,
                    parameters=sum(p.numel() for p in net.parameters()),best_selection=False))
            counts['completed_seeds']+=1
        assert counts==dict(completed_seeds=2,common_steps=1024,optimizer_updates=3072,student_images=24576)
        verify('training');assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc())
        if 'models' in locals():
            failure=assets/'interrupted-state.pt'
            torch.save(dict(counts=counts,seed=seed,step=locals().get('step'),models={m:n.state_dict() for m,n in models.items()},
                optimizers={m:o.state_dict() for m,o in optimizers.items()}),failure)
            write(out/'interrupted-state.json',dict(path=str(failure.relative_to(BASE.parents[2])),sha256=digest(failure)))
        raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,**counts))


if __name__=='__main__':main()
