"""Fixed matched four-model pilot; no teacher, latent target or adaptive length."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import copy
import shutil
import time
import traceback
from tf_io import BASE,ROOT,append,cache,digest,identity,read,stamp,unit,verify,write
from tf_core002 import FactorState
from tf_data import Pool8
from motion_transport_r74 import load_spatial
import cv2
import torch

MODELS=('square_spatial','square_causal','factor_spatial','factor_causal')


def optimizer(model):
    return torch.optim.Adam([dict(params=model.base.parameters(),lr=1e-5),
        dict(params=[p for name,p in model.named_parameters() if not name.startswith('base.')],lr=1e-3)],
        betas=(.9,.999),eps=1e-8,weight_decay=0)


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    assert read(BASE/'process/qualification002/qualification.json')['passed']
    out=BASE/'process/train001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('train001');assets.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False;models={};optimizers={}
    counts=dict(completed_seeds=0,common_steps=0,optimizer_updates=0,student_images=0,state_cell_frames=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('training'),
        models=MODELS,model_seeds=[0,1],steps_each=512,sampling_seed=2001,data_steps=[42000,42511],
        GPU=False,wall_clock_cutoff=False,qualification_states_inherited=False))
    try:
        available=next(int(r.split()[1]) for r in open('/proc/meminfo') if r.startswith('MemAvailable:'))
        assert available>=8*1024**2 and shutil.disk_usage(assets).free>=2*1024**3
        pool=Pool8();write(out/'data.json',pool.info)
        for seed in (0,1):
            original,source=load_spatial(seed);scale=unit(seed)
            torch.manual_seed(3160+seed);first=FactorState(original,scale,'square')
            models={name:copy.deepcopy(first) for name in MODELS}
            for name,net in models.items():net.kind=name.split('_')[0]
            optimizers={name:optimizer(net) for name,net in models.items()}
            write(out/f'F0-seed{seed}.json',dict(source=source,unit=scale,all_models_same_initial_weights=True))
            for step in range(512):
                low,target,meta=pool.batch(2001,42000+step);values={}
                for name,net in models.items():
                    optim=optimizers[name];optim.zero_grad(set_to_none=True)
                    prediction=net(low,'current' if name.endswith('spatial') else 'causal')
                    loss=(prediction-target).square().mean()
                    if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite {seed}/{name}/{step}')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    optim.step();assert all(torch.isfinite(p).all() for p in net.parameters())
                    values[name]=dict(RGB_MSE=float(loss.detach()),gradient_norm_before_clip=float(norm))
                    counts['optimizer_updates']+=1;counts['student_images']+=8;counts['state_cell_frames']+=8
                counts['common_steps']+=1
                append(out/'training.jsonl',dict(seed=seed,step=step+1,source=meta,statistics=values))
                if (step+1)%32==0:
                    row=dict(at=stamp(),seed=seed,step=step+1,seconds=time.perf_counter()-began,**counts)
                    append(out/'progress.jsonl',row);print(row,flush=True)
            for name,net in models.items():
                p=assets/f'seed{seed}-{name}-final512.pt'
                torch.save(dict(seed=seed,model=name,step=512,unit=scale,state_dict=net.state_dict(),
                    source=source,source_freeze=verify('training')),p)
                append(out/'final-manifest.jsonl',dict(seed=seed,model=name,step=512,unit=scale,
                    path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size,
                    parameters=5193,best_selection=False))
            counts['completed_seeds']+=1
        assert counts==dict(completed_seeds=2,common_steps=1024,optimizer_updates=4096,student_images=32768,state_cell_frames=32768),counts
        verify('training');assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc())
        if models:
            torch.save(dict(models={k:v.state_dict() for k,v in models.items()},
                optimizers={k:v.state_dict() for k,v in optimizers.items()},counts=counts),assets/'failure-state.pt')
        raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,**counts))


if __name__=='__main__':main()
