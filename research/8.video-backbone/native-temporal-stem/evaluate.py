"""Complete fixed held training-window comparison after all unique finals exist."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import json
import time
import traceback

from study_io import BASE,ROOT,append,cache,digest,identity,read,stamp,verify,write
from data import Pool8
from stem import make,sequence
from summarize import ARMS,summarize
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
    assert read(BASE/'process/train001/runtime.json')['completed_normally']
    out=BASE/'results/pilot001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('pilot001');assets.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False;rows=[]
    counts=dict(windows=0,backbone_images=0,deployment_bidirectional_pairs=0,GT_metric_bidirectional_pairs=0,
        output_rows=0,frame_rows=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('training'),
        GPU=False,independent_final=False,seeds=[0,1],sampling_seed=1980,sample_steps=[31000,31015],arms=ARMS))
    try:
        pool=Pool8();windows=[]
        for index in range(16):
            low,target,meta=pool.batch(1980,31000+index)
            gt=target[0].numpy().transpose(0,2,3,1).copy()*255
            reference=[half_forward_backward(gt[t-1],gt[t]) for t in range(1,8)]
            counts['GT_metric_bidirectional_pairs']+=7
            path=assets/f'window{index:02d}-input.npz'
            np.savez(path,input=low.numpy(),gt=target.numpy())
            record=dict(window=index,domain='SYN' if index%2==0 else 'ND',scene=meta['video'],source=meta,
                path=str(path.relative_to(ROOT)),sha256=digest(path),bytes=path.stat().st_size)
            append(out/'window-manifest.jsonl',record)
            windows.append((record,low,gt,reference));counts['windows']+=1
        finals=[json.loads(s) for s in (BASE/'process/train001/final-manifest.jsonl').read_text().splitlines()]
        assert len(finals)==6
        with torch.inference_mode():
            for seed in (0,1):
                original,provenance=load_spatial(seed);write(out/f'F0-seed{seed}.json',provenance)
                models={}
                for item in [r for r in finals if r['seed']==seed]:
                    path=ROOT/item['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
                    assert digest(path)==item['sha256']
                    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
                    assert checkpoint['step']==512 and checkpoint['seed']==seed and checkpoint['mode']==item['mode']
                    net=make(original,item['mode']!='plain');net.load_state_dict(checkpoint['state_dict'],strict=True)
                    models[item['mode']]=net.eval().requires_grad_(False)
                assert set(models)=={'plain','self','causal'}
                for record,low,gt,reference in windows:
                    key=f'seed{seed}-window{record["window"]:02d}';values={}
                    for arm,net,mode in [('F0',original,'plain'),('plain',models['plain'],'plain'),
                        ('self',models['self'],'self'),('causal',models['causal'],'causal'),('causal_current',models['causal'],'self')]:
                        raw=sequence(net,low,mode)[0];counts['backbone_images']+=8
                        append(out/'raw-ranges.jsonl',dict(key=key,arm=arm,minimum=float(raw.min()),maximum=float(raw.max()),
                            outside_fraction=float(((raw<0)|(raw>1)).float().mean())))
                        values[arm]=raw.clamp(0,1).numpy().transpose(0,2,3,1).copy()*255
                    for base in ('F0','plain','self'):
                        for suffix,motion in [('FB',half_forward_backward),('DIS',FixedDIS())]:
                            pipeline=RecursivePipeline(motion);result=[]
                            for t,frame in enumerate(values[base]):
                                value,field=pipeline.step(frame);result.append(value)
                                if t:
                                    append(out/'post-acceptance.jsonl',dict(key=key,arm=base+'_'+suffix,frame=t,
                                        accepted_fraction=float(field[1].mean())))
                                    counts['deployment_bidirectional_pairs']+=1
                            values[base+'_'+suffix]=np.stack(result)
                    path=assets/(key+'.npz');np.savez(path,input=low[0].numpy().transpose(0,2,3,1)*255,gt=gt,**values)
                    append(out/'prediction_manifest.jsonl',dict(key=key,window=record['window'],domain=record['domain'],scene=record['scene'],seed=seed,
                        path=str(path.relative_to(ROOT)),sha256=digest(path),bytes=path.stat().st_size))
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
        assert counts==dict(windows=16,backbone_images=1280,deployment_bidirectional_pairs=1344,
            GT_metric_bidirectional_pairs=112,output_rows=352,frame_rows=2816),counts
        summarize(rows,out);verify('training');assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,optimization_updates=0,timing_is_not_deployment=True,**counts))


if __name__=='__main__':main()
