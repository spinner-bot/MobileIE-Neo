"""Complete fixed TF1 task evaluation with shared per-model encoders and readout replay."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import json
import time
import traceback
from tf_io import BASE,ROOT,append,cache,digest,identity,read,stamp,unit,verify,write
from tf_core002 import FactorState
from tf_summary import ARMS,summarize
from tf_data import Pool8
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
    counts=dict(windows=0,encoder_images=0,decoder_images=0,state_cell_frames=0,
        deployment_bidirectional_pairs=0,GT_metric_bidirectional_pairs=0,output_rows=0,frame_rows=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('training'),
        GPU=False,sampling_seed=2000,data_steps=[43000,43015],arms=ARMS,independent_final=False,
        factor_square_reuses_same_z_h_delta=True,registered_cell_count_correction='process/count-clarification001.json'))
    try:
        pool=Pool8();windows=[]
        for i in range(16):
            low,target,meta=pool.batch(2000,43000+i)
            gt=target[0].numpy().transpose(0,2,3,1).copy()*255
            reference=[half_forward_backward(gt[t-1],gt[t]) for t in range(1,8)]
            counts['GT_metric_bidirectional_pairs']+=7
            p=assets/f'window{i:02d}-input-GT.npz';np.savez(p,input=low.numpy(),GT=target.numpy())
            record=dict(window=i,domain='SYN' if i%2==0 else 'ND',scene=meta['video'],source=meta,
                path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size)
            append(out/'window-manifest.jsonl',record);windows.append((record,low,gt,reference));counts['windows']+=1
        finals=[json.loads(s) for s in (BASE/'process/train001/final-manifest.jsonl').read_text().splitlines()]
        assert len(finals)==8
        with torch.inference_mode():
            for seed in (0,1):
                original,provenance=load_spatial(seed);scale=unit(seed);models={}
                write(out/f'F0-seed{seed}.json',provenance)
                for item in [r for r in finals if r['seed']==seed]:
                    p=ROOT/item['path'];assert p.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo') and digest(p)==item['sha256']
                    checkpoint=torch.load(p,map_location='cpu',weights_only=True)
                    assert checkpoint['step']==512 and checkpoint['seed']==seed and checkpoint['model']==item['model'] and checkpoint['unit']==scale
                    net=FactorState(original,scale,item['model'].split('_')[0]);net.load_state_dict(checkpoint['state_dict'],strict=True)
                    models[item['model']]=net.eval().requires_grad_(False)
                for record,low,gt,reference in windows:
                    key=f'seed{seed}-window{record["window"]:02d}'
                    raw=dict(F0=original(low.flatten(0,1)).unflatten(0,(1,8)))
                    counts['encoder_images']+=8;counts['decoder_images']+=8
                    for name,net in models.items():
                        z=net.encode(low);counts['encoder_images']+=8
                        if name.endswith('spatial'):plans=[(name,'current',False)]
                        else:
                            kind=name.split('_')[0]
                            plans=[(name,'causal',False),(kind+'_current','current',False),(kind+'_zero','causal',True)]
                        for output,route,zero in plans:
                            delta,state=net.deltas(z,route,zero);counts['state_cell_frames']+=8
                            assert torch.isfinite(state).all() and state.abs().max()<=1+1e-6
                            raw[output]=net.decode(z,delta);counts['decoder_images']+=8
                            append(out/'state-readout-statistics.jsonl',dict(key=key,arm=output,
                                state_min=float(state.min()),state_max=float(state.max()),delta_abs_mean=float(delta.abs().mean()),
                                head_self_square_abs_mean=float(((net.base.head.weight1*delta)*(net.base.head.weight2*delta)).abs().mean()),
                                not_noise_variance=True))
                            if output=='factor_causal':
                                raw['factor_square']=net.decode(z,delta,'square');counts['decoder_images']+=8
                    values={}
                    for arm,value in raw.items():
                        assert torch.isfinite(value).all()
                        append(out/'raw-ranges.jsonl',dict(key=key,arm=arm,minimum=float(value.min()),maximum=float(value.max()),
                            outside_fraction=float(((value<0)|(value>1)).float().mean())))
                        values[arm]=value[0].clamp(0,1).numpy().transpose(0,2,3,1).copy()*255
                    for base in ('F0','square_spatial','factor_spatial'):
                        for suffix,motion in [('FB',half_forward_backward),('DIS',FixedDIS())]:
                            pipeline=RecursivePipeline(motion);filtered=[]
                            for t,frame in enumerate(values[base]):
                                value,field=pipeline.step(frame);filtered.append(value)
                                if t:
                                    append(out/'post-acceptance.jsonl',dict(key=key,arm=base+'_'+suffix,frame=t,
                                        accepted_fraction=float(field[1].mean())))
                                    counts['deployment_bidirectional_pairs']+=1
                            values[base+'_'+suffix]=np.stack(filtered)
                    assert set(values)==set(ARMS)
                    p=assets/(key+'.npz');np.savez(p,input=low[0].numpy().transpose(0,2,3,1)*255,GT=gt,**values)
                    append(out/'prediction-manifest.jsonl',dict(key=key,seed=seed,**{k:record[k] for k in ('window','domain','scene')},
                        path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size))
                    for arm in ARMS:
                        assert np.isfinite(values[arm]).all()
                        summary,frames=evaluate(values[arm],gt,[r[0] for r in reference],[r[1] for r in reference])
                        for f in frames:
                            f['PSNR_ceiling_applied']=f['psnr_rgb']>=120;f['psnr_rgb']=min(f['psnr_rgb'],120.)
                        assert all(f['temporal_error'] is not None for f in frames[1:])
                        summary['psnr_rgb']=float(np.mean([f['psnr_rgb'] for f in frames]))
                        assert all(np.isfinite(v) for v in summary.values())
                        row=dict(key=key,seed=seed,**{k:record[k] for k in ('window','domain','scene')},arm=arm,**summary)
                        append(out/'per-sequence.jsonl',row);rows.append(row)
                        for f in frames:append(out/'per-frame.jsonl',dict(key=key,seed=seed,arm=arm,**f))
                        counts['output_rows']+=1;counts['frame_rows']+=8
                    progress=dict(at=stamp(),key=key,seconds=time.perf_counter()-began,**counts)
                    append(out/'progress.jsonl',progress);print(progress,flush=True)
        assert counts==dict(windows=16,encoder_images=1280,decoder_images=2560,state_cell_frames=2048,
            deployment_bidirectional_pairs=1344,GT_metric_bidirectional_pairs=112,output_rows=512,frame_rows=4096),counts
        summarize(rows,out);verify('training');assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,optimization_updates=0,**counts))


if __name__=='__main__':main()
