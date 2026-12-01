"""Fixed SYN-only conditional feature pretraining, no joint RGB optimization yet."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import copy
import shutil
import time
import traceback

from cf_io import BASE,ROOT,append,cache,digest,identity,read,stamp,unit,verify,write
from cf_core import FeatureModel,clean_label,marginal_nll
from cf_data import Pool8
from motion_transport_r74 import load_spatial
import cv2
import torch


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    assert read(BASE/'process/qualification001/qualification.json')['passed']
    out=BASE/'process/pretrain001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('pretrain001');assets.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False
    counts=dict(completed_seeds=0,common_steps=0,optimizer_updates=0,G_images=0,observation_encoder_images=0,label_encoder_images=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('pretrain'),
        steps=256,routes=['current','temporal'],sampling_seed=1991,sample_step_start=34000,sample_step_stride=2,
        model_seeds=[0,1],GPU=False,qualification_state_inherited=False,wall_clock_cutoff=False))
    try:
        available=next(int(r.split()[1]) for r in open('/proc/meminfo') if r.startswith('MemAvailable:'))
        assert available>=8*1024**2 and shutil.disk_usage(assets).free>=2*1024**3
        pool=Pool8();write(out/'data.json',dict(**pool.info,ND_preloaded_by_original_sampler_but_not_used_for_latent_supervision=True))
        for seed in (0,1):
            original,provenance=load_spatial(seed);scale=unit(seed);torch.manual_seed(2806+seed)
            one=FeatureModel(original,scale)
            models=dict(current=one,temporal=copy.deepcopy(one))
            optimizers={r:torch.optim.Adam(m.predictor.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8,weight_decay=0)
                for r,m in models.items()}
            write(out/f'F0-seed{seed}.json',dict(source=provenance,unit=scale,fixed_encoder=True))
            for step in range(256):
                low,target,meta=pool.batch(1991,34000+2*step);assert meta['source']=='davis_synthetic'
                with torch.no_grad():
                    z=one.encode(low);label=clean_label(one,target,'SYN')
                counts['observation_encoder_images']+=8;counts['label_encoder_images']+=8
                values={}
                for route,net in models.items():
                    optimizer=optimizers[route];optimizer.zero_grad(set_to_none=True)
                    mean,v=net.distribution(z,route);loss=marginal_nll(mean,v,label)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite marginal NLL')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.predictor.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step();assert all(torch.isfinite(p).all() for p in net.predictor.parameters())
                    values[route]=dict(NLL=float(loss.detach()),MSE=float((mean-label).square().mean().detach()),
                        mean_variance=float(v.mean().detach()),gradient_norm_before_clip=float(norm))
                    counts['optimizer_updates']+=1;counts['G_images']+=8
                counts['common_steps']+=1
                append(out/'training.jsonl',dict(seed=seed,step=step+1,source=meta,statistics=values))
                if (step+1)%32==0:
                    row=dict(at=stamp(),seed=seed,step=step+1,seconds=time.perf_counter()-began,**counts)
                    append(out/'progress.jsonl',row);print(row,flush=True)
            for route,net in models.items():
                path=assets/f'seed{seed}-{route}-G-final256.pt'
                torch.save(dict(seed=seed,route=route,step=256,unit=scale,predictor=net.predictor.state_dict(),
                    source=provenance,source_freeze=verify('pretrain')),path)
                append(out/'final-manifest.jsonl',dict(seed=seed,route=route,step=256,unit=scale,
                    path=str(path.relative_to(ROOT)),sha256=digest(path),bytes=path.stat().st_size,parameters_G=1908,best_selection=False))
            counts['completed_seeds']+=1
        assert counts==dict(completed_seeds=2,common_steps=512,optimizer_updates=1024,G_images=8192,
            observation_encoder_images=4096,label_encoder_images=4096),counts
        verify('pretrain');assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,joint_RGB_optimizer_updates=0,**counts))


if __name__=='__main__':main()
