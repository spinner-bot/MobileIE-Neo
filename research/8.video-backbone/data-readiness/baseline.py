"""Fixed CPU reference transfer on the complete four-source SDSD subset."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import shutil
import time
import traceback

from baseline_io import BASE,ROOT,append,cache,digest,identity,read,stamp,verify,write
from baseline_summary import ARMS,summarize
from motion_transport_r74 import load_spatial
from half_motion_r4 import half_forward_backward
from fixed_dis_r86 import FixedDIS,RecursivePipeline
from exploration_r2_data import evaluate
import cv2
import numpy as np
import torch


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);os.nice(5)
    prepared=read(BASE/'process/preparation002/manifest.json')
    assert prepared['completed'] and prepared['view_count']==8
    reviewed=read(BASE/'report/preparation002/actual-review001.json')
    assert len(reviewed['actually_viewed_PNGs'])==4
    assert shutil.disk_usage(ROOT/'.cache').free>=2*1024**3
    out,assets=BASE/'results/baseline001',cache('baseline001')
    out.mkdir(parents=True,exist_ok=False);assets.mkdir(parents=True,exist_ok=False)
    began,normal=time.perf_counter(),False
    counts=dict(views=0,F0_images=0,GT_metric_bidirectional_pairs=0,
                classical_deployment_bidirectional_pairs=0,output_rows=0,frame_rows=0)
    rows=[]
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify(),
        prepared_manifest_sha256=digest(BASE/'process/preparation002/manifest.json'),
        arms=ARMS,seeds=[0,1],SDSD_training_updates=0,future_frames=0,GPU=False,
        independent_final=False,official_test_opened=False))
    try:
        data=[]
        for item in prepared['views']:
            path=ROOT/item['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
            assert digest(path)==item['sha256']
            with np.load(path,allow_pickle=False) as bundle:
                low=bundle['input'].copy();gt=bundle['gt'].copy()
            assert low.dtype==gt.dtype==np.uint8 and low.shape==gt.shape==tuple(item['input_shape'])
            target=gt.astype(np.float32)
            reference=[]
            for t in range(1,16):
                flow,mask=half_forward_backward(target[t-1],target[t]);reference.append((flow,mask))
                magnitude=np.linalg.norm(flow,axis=2)
                append(out/'reference-motion.jsonl',dict(scene=item['scene'],view=item['view'],frame=t,
                    magnitude_median_pixels=float(np.median(magnitude)),magnitude_p95_pixels=float(np.percentile(magnitude,95)),
                    estimated_acceptance_fraction=float(mask.mean()),physical_ground_truth=False))
                counts['GT_metric_bidirectional_pairs']+=1
            data.append((item,low,target,reference));counts['views']+=1
            append(out/'sources.jsonl',item)
        with torch.inference_mode():
            for seed in (0,1):
                net,provenance=load_spatial(seed);write(out/f'F0-seed{seed}.json',provenance)
                for item,low,target,reference in data:
                    scene,view,domain=item['scene'],item['view'],item['domain']
                    key=f'seed{seed}-{scene}-{view}'
                    tensor=torch.from_numpy(low.transpose(0,3,1,2).copy().astype(np.float32)/255)
                    raw=torch.stack([net(frame[None])[0] for frame in tensor])
                    counts['F0_images']+=16
                    append(out/'raw-ranges.jsonl',dict(key=key,minimum=float(raw.min()),maximum=float(raw.max()),
                        outside_fraction=float(((raw<0)|(raw>1)).float().mean())))
                    values=dict(input=low.astype(np.float32),F0=raw.clamp(0,1).numpy().transpose(0,2,3,1).copy()*255)
                    for suffix,motion in [('FB',half_forward_backward),('DIS',FixedDIS())]:
                        pipeline=RecursivePipeline(motion);post=[]
                        for t,frame in enumerate(values['F0']):
                            value,field=pipeline.step(frame);post.append(value)
                            if t:
                                append(out/'post-acceptance.jsonl',dict(key=key,scene=scene,view=view,seed=seed,
                                    suffix=suffix,frame=t,accepted_fraction=float(field[1].mean())))
                                counts['classical_deployment_bidirectional_pairs']+=1
                            else:assert field is None and np.array_equal(value,frame)
                        values['F0_'+suffix]=np.stack(post)
                    path=assets/(key+'.npz');np.savez(path,gt=target,**values)
                    append(out/'prediction_manifest.jsonl',dict(key=key,scene=scene,view=view,domain=domain,seed=seed,
                        path=str(path.relative_to(ROOT)),sha256=digest(path),bytes=path.stat().st_size,
                        source_view=item,future_frames=0,SDSD_training_updates=0))
                    for arm in ARMS:
                        assert np.isfinite(values[arm]).all()
                        summary,frames=evaluate(values[arm],target,[r[0] for r in reference],[r[1] for r in reference])
                        assert all(f['temporal_error'] is not None for f in frames[1:])
                        for f in frames:
                            f['PSNR_ceiling_applied']=f['psnr_rgb']>=120
                            f['psnr_rgb']=min(f['psnr_rgb'],120.)
                        summary['psnr_rgb']=float(np.mean([f['psnr_rgb'] for f in frames]))
                        assert all(np.isfinite(v) for v in summary.values())
                        row=dict(key=key,scene=scene,view=view,domain=domain,seed=seed,arm=arm,**summary)
                        rows.append(row);append(out/'per_sequence.jsonl',row)
                        for f in frames:append(out/'per_frame.jsonl',dict(key=key,scene=scene,view=view,domain=domain,seed=seed,arm=arm,**f))
                        counts['output_rows']+=1;counts['frame_rows']+=16
                    print(dict(at=stamp(),seed=seed,scene=scene,view=view,**counts),flush=True)
        expected=dict(views=8,F0_images=256,GT_metric_bidirectional_pairs=120,
            classical_deployment_bidirectional_pairs=480,output_rows=64,frame_rows=1024)
        assert counts==expected,(counts,expected)
        summarize(rows,out);verify();assert not torch.cuda.is_initialized()
        normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,new_optimization_updates=0,GPU=False,
            timing_is_mixed_evaluation_not_deployment=True,**counts))


if __name__=='__main__':main()
