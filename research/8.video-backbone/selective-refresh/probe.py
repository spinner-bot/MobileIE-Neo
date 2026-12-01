"""One CPU C1 pilot; unique inputs shared by both original frozen model seeds."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
import hashlib
import sys
import time
import traceback

from io_c1 import BASE, ROOT, append, cache, digest, identity, read, stamp, verify, write
sys.path.insert(0, str(ROOT/'research/8.video-backbone/instant-video'))
from pool8 import Pool8
from motion_transport_r74 import load_spatial
from half_motion_r4 import half_forward_backward
from fixed_dis_r86 import FixedDIS, RecursivePipeline
from exploration_r2_data import evaluate
from refresh import Refresh, rgb_refresh
from summarize_c1 import ARMS, summarize
import cv2
import numpy as np
import torch


def images(value):
    return value.clamp(0, 1).numpy().transpose(0, 2, 3, 1).copy()*255


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    os.nice(5)
    assert read(BASE/'process/preflight001/runtime.json')['completed_normally']
    assert read(BASE/'process/preflight001/qualification.json')['passed']
    out, assets = BASE/'results/probe001', cache('probe001')
    out.mkdir(parents=True, exist_ok=False)
    assets.mkdir(parents=True, exist_ok=False)
    began, normal = time.perf_counter(), False
    counts = dict(unique_windows=0, reference_F0_frames=0, initial_dense_prefix_frames=0,
        partial_backbone_frame_steps=0, partial_prefix_patches=0, body_readout_frames=0,
        classical_deployment_bidirectional_pairs=0, GT_metric_FB_pairs=0, output_rows=0, frame_rows=0)
    rows, work = [], []
    write(out/'config.json',dict(at=stamp(), process=identity(), source_freeze=verify(),
          sampling_seed=1960, steps=list(range(30000,30008)), model_seeds=[0,1], arms=ARMS,
          GPU_used=False, new_DEV=False, independent_final=False, future_frames=0))
    try:
        pool = Pool8()
        write(out/'data.json',pool.info)
        clips = []
        for step in range(30000,30008):
            low, gt, meta = pool.batch(1960,step)
            target = gt[0].numpy().transpose(0,2,3,1).copy()*255
            reference = [half_forward_backward(target[t-1],target[t]) for t in range(1,8)]
            clips.append((step,low,gt,target,reference,meta))
            counts['unique_windows'] += 1
            counts['GT_metric_FB_pairs'] += 7
            append(out/'windows.jsonl',dict(draw=f'step{step}',domain='SYN' if step%2==0 else 'ND',
                metadata=meta, low_sha256=hashlib.sha256(low.numpy().tobytes()).hexdigest(),
                GT_sha256=hashlib.sha256(gt.numpy().tobytes()).hexdigest()))
        with torch.inference_mode():
            for seed in (0,1):
                net, provenance = load_spatial(seed)
                write(out/f'F0-seed{seed}.json',provenance)
                for step,low,gt,target,reference,meta in clips:
                    domain,draw = ('SYN' if step%2==0 else 'ND'),f'step{step}'
                    key = f'seed{seed}-{draw}'
                    raw = dict(F0=torch.cat([net(x[None]) for x in low[0]]))
                    counts['reference_F0_frames'] += 8
                    deltas = []
                    for route in ('delta','cycle'):
                        stream,values = Refresh(net,route),[]
                        for t,frame in enumerate(low[0]):
                            value,record = stream.step(frame[None])
                            values.append(value)
                            append(out/'refresh-records.jsonl',dict(key=key,seed=seed,domain=domain,
                                   route=route,**record))
                            if route=='delta': deltas.append(record)
                        raw['body_'+route] = torch.cat(values)
                        assert torch.equal(raw['body_'+route][0],raw['F0'][0])
                        cost = dict(key=key,seed=seed,domain=domain,arm='body_'+route,
                            **stream.work,persistent_tensor_bytes=stream.state_bytes(),
                            Conv_MAC_ratio_to_F0=stream.work['Conv_MAC']/(8*(3828*128*128+144)))
                        work.append(cost);append(out/'work.jsonl',cost)
                        counts['initial_dense_prefix_frames'] += stream.work['dense_prefix_frames']
                        counts['partial_backbone_frame_steps'] += stream.work['partial_frame_steps']
                        counts['partial_prefix_patches'] += stream.work['partial_prefix_patches']
                        counts['body_readout_frames'] += stream.work['readout_frames']
                    rgb,state = [],None
                    for t,record in enumerate(deltas):
                        state=rgb_refresh(state,raw['F0'][t:t+1],record['selected'])
                        rgb.append(state.clone())
                    raw['rgb_delta']=torch.cat(rgb)
                    values = {arm:images(v) for arm,v in raw.items()}
                    for suffix,estimator in [('FB',half_forward_backward),('DIS',FixedDIS())]:
                        pipeline=RecursivePipeline(estimator)
                        values['F0_'+suffix]=np.stack([pipeline.step(frame)[0] for frame in values['F0']])
                        counts['classical_deployment_bidirectional_pairs'] += 7
                    assert set(values)==set(ARMS)
                    path=assets/f'{key}.npz'
                    np.savez_compressed(path,gt=target,low=low[0].numpy().transpose(0,2,3,1)*255,**values)
                    append(out/'prediction_manifest.jsonl',dict(key=key,draw=draw,seed=seed,domain=domain,
                        path=str(path.relative_to(ROOT)),sha256=digest(path),future_frames=0,
                        low_sha256=hashlib.sha256(low.numpy().tobytes()).hexdigest(),
                        GT_sha256=hashlib.sha256(gt.numpy().tobytes()).hexdigest()))
                    append(out/'raw-ranges.jsonl',dict(key=key,values={arm:dict(min=float(v.min()),max=float(v.max()),
                        outside_fraction=float(((v<0)|(v>1)).float().mean())) for arm,v in raw.items()}))
                    for arm in ARMS:
                        assert np.isfinite(values[arm]).all()
                        summary,frames=evaluate(values[arm],target,[r[0] for r in reference],[r[1] for r in reference])
                        assert all(f['temporal_error'] is not None for f in frames[1:])
                        for f in frames:
                            f['PSNR_ceiling_applied']=f['psnr_rgb']>=120
                            f['psnr_rgb']=min(f['psnr_rgb'],120.)
                        summary['psnr_rgb']=float(np.mean([f['psnr_rgb'] for f in frames]))
                        assert all(np.isfinite(v) for v in summary.values())
                        row=dict(key=key,draw=draw,seed=seed,domain=domain,arm=arm,**summary)
                        rows.append(row);append(out/'per_sequence.jsonl',row)
                        for f in frames:append(out/'per_frame.jsonl',dict(key=key,draw=draw,seed=seed,domain=domain,arm=arm,**f))
                        counts['output_rows']+=1;counts['frame_rows']+=8
                    print(dict(seed=seed,step=step,counts=counts),flush=True)
        expected=dict(unique_windows=8,reference_F0_frames=128,initial_dense_prefix_frames=32,
            partial_backbone_frame_steps=224,partial_prefix_patches=896,body_readout_frames=256,
            classical_deployment_bidirectional_pairs=224,GT_metric_FB_pairs=56,output_rows=96,frame_rows=768)
        assert counts==expected,(counts,expected)
        summarize(rows,work,out)
        verify();assert not torch.cuda.is_initialized()
        normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU_used=False,new_optimization_updates=0,**counts))


if __name__=='__main__':
    main()
