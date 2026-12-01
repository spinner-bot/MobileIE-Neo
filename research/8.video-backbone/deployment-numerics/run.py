"""One fixed original-F0 numerical deployment profile, no training or GPU."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import shutil
import sys
import time
import traceback
from dn_io import BASE,ROOT,append,cache,digest,identity,read,session,stamp,verify,write
from dn_quant import export_and_qualify,quantize
from dn_summary import ARMS,summarize
from motion_transport_r74 import load_spatial
from half_motion_r4 import half_forward_backward
from fixed_dis_r86 import FixedDIS,RecursivePipeline
from exploration_r2_data import evaluate
sys.path.insert(0,str(ROOT/'research/8.video-backbone/native-temporal-stem'))
from data import Pool8
import cv2
import numpy as np
import onnxruntime as ort
import torch


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    out=BASE/'results/profile001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('profile001');assets.mkdir(parents=True,exist_ok=False)
    os.chdir(assets)
    began=time.perf_counter();normal=False;rows=[]
    counts=dict(export_trace_calls=0,qualification_PyTorch_images=0,qualification_ORT_images=0,
        calibration_ORT_images=0,task_CNN_images=0,deployment_bidirectional_pairs=0,
        GT_metric_bidirectional_pairs=0,output_rows=0,frame_rows=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify(),GPU=False,
        precision_profile='all6Conv static S8S8 QDQ, per-channel weights, MinMax activations',
        calibration_sampling_seed=1993,calibration_data_steps=[40000,40003],
        evaluation_sampling_seed=1992,evaluation_data_steps=[41000,41015],
        CPU2_OpenCV1_ORT_intra2_inter1=True,onnxruntime=ort.__version__,
        phone_or_deployment_speed_evidence=False,automatic_scientific_retry=False,wall_clock_cutoff=False))
    try:
        available=next(int(r.split()[1]) for r in open('/proc/meminfo') if r.startswith('MemAvailable:'))
        assert available>=8*1024**2 and shutil.disk_usage(assets).free>=2*1024**3
        fp32s={}
        for seed in (0,1):
            original,provenance=load_spatial(seed);original.eval().requires_grad_(False)
            write(out/f'F0-seed{seed}.json',provenance)
            fp32s[seed]=export_and_qualify(original,seed,assets,out,counts)
            print(dict(at=stamp(),stage='FP32_qualified',seed=seed,**counts),flush=True)
        pool=Pool8();write(out/'data.json',pool.info);calibration=[]
        for i in range(4):
            low,target,meta=pool.batch(1993,40000+i)
            p=assets/f'calibration-window{i}-input-GT.npz';np.savez(p,input=low.numpy(),GT=target.numpy())
            append(out/'calibration-manifest.jsonl',dict(window=i,source=meta,
                path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size))
            calibration.extend([low[0,t].numpy()[None].copy() for t in range(8)])
        assert len(calibration)==32
        windows=[]
        for i in range(16):
            low,target,meta=pool.batch(1992,41000+i)
            gt=target[0].numpy().transpose(0,2,3,1).copy()*255
            fields=[half_forward_backward(gt[t-1],gt[t]) for t in range(1,8)]
            counts['GT_metric_bidirectional_pairs']+=7
            p=assets/f'window{i:02d}-input-GT.npz';np.savez(p,input=low.numpy(),GT=target.numpy())
            record=dict(window=i,domain='SYN' if i%2==0 else 'ND',scene=meta['video'],source=meta,
                path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size)
            append(out/'window-manifest.jsonl',record);windows.append((record,low,gt,fields))
        for seed in (0,1):
            q=quantize(fp32s[seed],seed,calibration,assets,out,counts)
            runtimes=dict(FP32=session(fp32s[seed]),INT8=session(q))
            for record,low,gt,fields in windows:
                key=f'seed{seed}-window{record["window"]:02d}';values={}
                for kind,runtime in runtimes.items():
                    frames=[]
                    for t in range(8):
                        raw=runtime.run(['output'],{'input':low[0,t].numpy()[None]})[0]
                        counts['task_CNN_images']+=1;assert raw.shape==(1,3,128,128) and np.isfinite(raw).all()
                        append(out/'raw-ranges.jsonl',dict(key=key,arm=kind,frame=t,
                            minimum=float(raw.min()),maximum=float(raw.max()),outside_fraction=float(((raw<0)|(raw>1)).mean())))
                        frames.append(np.clip(raw[0].transpose(1,2,0),0,1).copy()*255)
                    values[kind]=np.stack(frames)
                    for suffix,motion in [('FB',half_forward_backward),('DIS',FixedDIS())]:
                        pipeline=RecursivePipeline(motion);filtered=[]
                        for t,frame in enumerate(values[kind]):
                            value,field=pipeline.step(frame);filtered.append(value)
                            if t:
                                counts['deployment_bidirectional_pairs']+=1
                                append(out/'post-acceptance.jsonl',dict(key=key,arm=kind+'_'+suffix,frame=t,
                                    accepted_fraction=float(field[1].mean())))
                        values[kind+'_'+suffix]=np.stack(filtered)
                p=assets/(key+'.npz');np.savez(p,input=low[0].numpy().transpose(0,2,3,1)*255,GT=gt,**values)
                append(out/'prediction-manifest.jsonl',dict(key=key,seed=seed,**{k:record[k] for k in ('window','domain','scene')},
                    path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size))
                for arm in ARMS:
                    assert np.isfinite(values[arm]).all()
                    summary,frames=evaluate(values[arm],gt,[r[0] for r in fields],[r[1] for r in fields])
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
        assert counts['qualification_PyTorch_images']==counts['qualification_ORT_images']==4
        assert {k:v for k,v in counts.items() if k not in ('export_trace_calls','qualification_PyTorch_images','qualification_ORT_images')}==dict(
            calibration_ORT_images=64,task_CNN_images=512,deployment_bidirectional_pairs=896,
            GT_metric_bidirectional_pairs=112,output_rows=192,frame_rows=1536),counts
        summarize(rows,out);verify();assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,optimization_updates=0,**counts))


if __name__=='__main__':main()
