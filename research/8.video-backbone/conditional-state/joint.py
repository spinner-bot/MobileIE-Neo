"""Gate-conditioned four-arm joint RGB/latent pilot, fixed final512 only."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import json
import shutil
import time
import traceback
from cf_io import BASE,ROOT,append,cache,digest,identity,read,stamp,unit,verify,write
from cf_core import FeatureModel,clean_label,marginal_nll
from cf_data import Pool8
from motion_transport_r74 import load_spatial
import cv2
import torch

ARMS=('spatial_point','spatial_moment','temporal_point','temporal_moment')


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    assert read(BASE/'results/precheck001/runtime.json')['completed_normally']
    assert read(BASE/'results/precheck001/gates.json')['all_four_passed'], 'No local gate rescue'
    out=BASE/'process/joint001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('joint001');assets.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False
    counts=dict(completed_seeds=0,common_steps=0,optimizer_updates=0,G_images=0,
        observation_encoder_images=0,label_encoder_images=0,decoder_images=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('joint'),
        steps=512,arms=ARMS,sampling_seed=1991,data_step_start=36000,model_seeds=[0,1],
        optimizer_moments_inherited=False,encoder_frozen=True,GPU=False,wall_clock_cutoff=False))
    try:
        available=next(int(r.split()[1]) for r in open('/proc/meminfo') if r.startswith('MemAvailable:'))
        assert available>=8*1024**2 and shutil.disk_usage(assets).free>=4*1024**3
        pool=Pool8();write(out/'data.json',pool.info)
        warm=[json.loads(r) for r in (BASE/'process/pretrain001/final-manifest.jsonl').read_text().splitlines()]
        for seed in (0,1):
            original,provenance=load_spatial(seed);scale=unit(seed);models={};optimizers={}
            for arm in ARMS:
                route='current' if arm.startswith('spatial') else 'temporal'
                item=next(r for r in warm if r['seed']==seed and r['route']==route)
                p=ROOT/item['path'];assert digest(p)==item['sha256']
                state=torch.load(p,map_location='cpu',weights_only=True)
                assert state['unit']==scale and state['step']==256
                net=FeatureModel(original,scale,moment=arm.endswith('moment'))
                net.predictor.load_state_dict(state['predictor'],strict=True)
                models[arm]=net
                optimizers[arm]=torch.optim.Adam([
                    dict(params=net.predictor.parameters(),lr=1e-3),
                    dict(params=[p for p in net.net.parameters() if p.requires_grad],lr=1e-5)],
                    betas=(.9,.999),eps=1e-8,weight_decay=0)
            write(out/f'F0-seed{seed}.json',dict(source=provenance,unit=scale,
                initial_post_pretraining_output_not_claimed_identical_to_F0=True))
            for step in range(512):
                low,target,meta=pool.batch(1991,36000+step)
                domain='SYN' if meta['source']=='davis_synthetic' else 'ND'
                with torch.no_grad():
                    z=models['spatial_point'].encode(low)
                    label=clean_label(models['spatial_point'],target,domain) if domain=='SYN' else None
                counts['observation_encoder_images']+=8
                counts['label_encoder_images']+=8 if domain=='SYN' else 0
                values={}
                for arm,net in models.items():
                    optimizer=optimizers[arm];optimizer.zero_grad(set_to_none=True)
                    mean,v=net.distribution(z,'current' if arm.startswith('spatial') else 'temporal')
                    prediction=net.decode(mean,v)
                    rgb=(prediction-target).square().mean()
                    latent=marginal_nll(mean,v,label) if domain=='SYN' else rgb.new_zeros(())
                    loss=rgb+.001*latent
                    if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite {seed}/{arm}/{step}')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(
                        [p for p in net.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                    optimizer.step();assert all(torch.isfinite(p).all() for p in net.parameters())
                    values[arm]=dict(loss=float(loss.detach()),RGB_MSE=float(rgb.detach()),
                        latent_NLL=float(latent.detach()),latent_supervised=domain=='SYN',
                        mean_variance=float(v.mean().detach()),gradient_norm_before_clip=float(norm))
                    counts['optimizer_updates']+=1;counts['G_images']+=8;counts['decoder_images']+=8
                counts['common_steps']+=1
                append(out/'training.jsonl',dict(seed=seed,step=step+1,domain=domain,source=meta,statistics=values))
                if (step+1)%32==0:
                    row=dict(at=stamp(),seed=seed,step=step+1,seconds=time.perf_counter()-began,**counts)
                    append(out/'progress.jsonl',row);print(row,flush=True)
            for arm,net in models.items():
                p=assets/f'seed{seed}-{arm}-final512.pt'
                torch.save(dict(seed=seed,arm=arm,step=512,unit=scale,state_dict=net.state_dict(),
                    source=provenance,source_freeze=verify('joint')),p)
                append(out/'final-manifest.jsonl',dict(seed=seed,arm=arm,step=512,unit=scale,
                    path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size,
                    parameters_total=5983,parameters_joint_active=3751,best_selection=False))
            counts['completed_seeds']+=1
        assert counts==dict(completed_seeds=2,common_steps=1024,optimizer_updates=4096,G_images=32768,
            observation_encoder_images=8192,label_encoder_images=4096,decoder_images=32768),counts
        verify('joint');assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,**counts))


if __name__=='__main__':main()
