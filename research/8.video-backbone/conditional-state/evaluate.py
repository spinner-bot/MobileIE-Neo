"""Complete fixed 14-arm task evaluation, sharing the unchanged encoder/metric field."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import json
import time
import traceback
from cf_io import BASE,ROOT,append,cache,digest,identity,read,stamp,unit,verify,write
from cf_core import FeatureModel,clean_label,marginal_nll
from cf_data import Pool8
from cf_summary import ARMS,summarize
from motion_transport_r74 import load_spatial
from half_motion_r4 import half_forward_backward
from fixed_dis_r86 import FixedDIS,RecursivePipeline
from exploration_r2_data import evaluate
import cv2
import numpy as np
import torch


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    assert read(BASE/'process/joint001/runtime.json')['completed_normally']
    out=BASE/'results/task001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('task001');assets.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False;rows=[]
    counts=dict(windows=0,observation_encoder_images=0,label_encoder_images=0,decoder_images=0,G_images=0,
        deployment_bidirectional_pairs=0,GT_metric_bidirectional_pairs=0,output_rows=0,frame_rows=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('joint'),
        GPU=False,independent_final=False,seeds=[0,1],sampling_seed=1990,data_steps=[39000,39015],arms=ARMS))
    try:
        pool=Pool8();windows=[]
        for index in range(16):
            low,target,meta=pool.batch(1990,39000+index)
            gt=target[0].numpy().transpose(0,2,3,1).copy()*255
            reference=[half_forward_backward(gt[t-1],gt[t]) for t in range(1,8)]
            counts['GT_metric_bidirectional_pairs']+=7
            p=assets/f'window{index:02d}-input-GT.npz';np.savez(p,input=low.numpy(),GT=target.numpy())
            record=dict(window=index,domain='SYN' if index%2==0 else 'ND',scene=meta['video'],source=meta,
                path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size)
            append(out/'window-manifest.jsonl',record)
            windows.append((record,low,target,gt,reference));counts['windows']+=1
        finals=[json.loads(s) for s in (BASE/'process/joint001/final-manifest.jsonl').read_text().splitlines()]
        assert len(finals)==8
        with torch.inference_mode():
            for seed in (0,1):
                original,provenance=load_spatial(seed);scale=unit(seed)
                baseline=FeatureModel(original,scale).eval().requires_grad_(False);models={}
                write(out/f'F0-seed{seed}.json',dict(source=provenance,unit=scale))
                for item in [r for r in finals if r['seed']==seed]:
                    p=ROOT/item['path'];assert p.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
                    assert digest(p)==item['sha256']
                    state=torch.load(p,map_location='cpu',weights_only=True)
                    assert state['step']==512 and state['seed']==seed and state['arm']==item['arm'] and state['unit']==scale
                    net=FeatureModel(original,scale,moment=item['arm'].endswith('moment'))
                    net.load_state_dict(state['state_dict'],strict=True)
                    assert all(torch.equal(p,q) for p,q in zip(net.net.head.block1.parameters(),baseline.net.head.block1.parameters()))
                    models[item['arm']]=net.eval().requires_grad_(False)
                assert set(models)=={'spatial_point','spatial_moment','temporal_point','temporal_moment'}
                for record,low,target,gt,reference in windows:
                    key=f'seed{seed}-window{record["window"]:02d}';values={};raws={}
                    z=baseline.encode(low);counts['observation_encoder_images']+=8
                    label=clean_label(baseline,target,'SYN') if record['domain']=='SYN' else None
                    counts['label_encoder_images']+=8 if label is not None else 0
                    raws['F0']=baseline.decode(z,torch.ones_like(z));counts['decoder_images']+=8
                    for arm,net in models.items():
                        route='current' if arm.startswith('spatial') else 'temporal'
                        routes=[(arm,route)]+([(arm+'_current','current')] if route=='temporal' else [])
                        for output,mode in routes:
                            mean,v=net.distribution(z,mode);counts['G_images']+=8
                            raws[output]=net.decode(mean,v);counts['decoder_images']+=8
                            if label is not None:
                                append(out/'latent-statistics.jsonl',dict(key=key,arm=output,
                                    NLL=float(marginal_nll(mean,v,label)),MSE=float((mean-label).square().mean()),
                                    mean_variance=float(v.mean()),not_claimed_joint_posterior=True))
                            if output=='temporal_moment':
                                raws['temporal_moment_zeroV']=net.decode(mean,v,zero_variance=True)
                                counts['decoder_images']+=8
                    for arm,raw in raws.items():
                        assert torch.isfinite(raw).all()
                        append(out/'raw-ranges.jsonl',dict(key=key,arm=arm,minimum=float(raw.min()),maximum=float(raw.max()),
                            outside_fraction=float(((raw<0)|(raw>1)).float().mean())))
                        values[arm]=raw[0].clamp(0,1).numpy().transpose(0,2,3,1).copy()*255
                    for base in ('F0','spatial_point','spatial_moment'):
                        for suffix,motion in [('FB',half_forward_backward),('DIS',FixedDIS())]:
                            pipeline=RecursivePipeline(motion);result=[]
                            for t,frame in enumerate(values[base]):
                                value,field=pipeline.step(frame);result.append(value)
                                if t:
                                    append(out/'post-acceptance.jsonl',dict(key=key,arm=base+'_'+suffix,frame=t,
                                        accepted_fraction=float(field[1].mean())))
                                    counts['deployment_bidirectional_pairs']+=1
                            values[base+'_'+suffix]=np.stack(result)
                    assert set(values)==set(ARMS)
                    p=assets/(key+'.npz');np.savez(p,input=low[0].numpy().transpose(0,2,3,1)*255,GT=gt,**values)
                    append(out/'prediction-manifest.jsonl',dict(key=key,window=record['window'],domain=record['domain'],scene=record['scene'],seed=seed,
                        path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size))
                    for arm in ARMS:
                        assert np.isfinite(values[arm]).all()
                        summary,frames=evaluate(values[arm],gt,[r[0] for r in reference],[r[1] for r in reference])
                        for f in frames:
                            f['PSNR_ceiling_applied']=f['psnr_rgb']>=120;f['psnr_rgb']=min(f['psnr_rgb'],120.)
                        assert all(f['temporal_error'] is not None for f in frames[1:])
                        summary['psnr_rgb']=float(np.mean([f['psnr_rgb'] for f in frames]))
                        assert all(np.isfinite(v) for v in summary.values())
                        row=dict(key=key,window=record['window'],domain=record['domain'],scene=record['scene'],seed=seed,arm=arm,**summary)
                        rows.append(row);append(out/'per_sequence.jsonl',row)
                        for f in frames:append(out/'per_frame.jsonl',dict(key=key,window=record['window'],domain=record['domain'],scene=record['scene'],seed=seed,arm=arm,**f))
                        counts['output_rows']+=1;counts['frame_rows']+=8
                    print(dict(at=stamp(),key=key,seconds=time.perf_counter()-began,**counts),flush=True)
        assert counts==dict(windows=16,observation_encoder_images=256,label_encoder_images=128,
            decoder_images=2048,G_images=1536,deployment_bidirectional_pairs=1344,
            GT_metric_bidirectional_pairs=112,output_rows=448,frame_rows=3584),counts
        summarize(rows,out);verify('joint');assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,optimization_updates=0,timing_is_not_deployment=True,**counts))


if __name__=='__main__':main()
