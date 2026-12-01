"""One finite CPU evaluation; published denoiser is a reference, not our method."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import json
import shutil
import time
import traceback

from nr_io import BASE,ROOT,append,digest,identity,owned_cache,read,stamp,verify_preflight,write
from adapter import denoise,load_reference
from summary import NEW,summarize
from motion_transport_r74 import load_spatial
from half_motion_r4 import half_forward_backward
from exploration_r2_data import evaluate
import cv2
import numpy as np
import torch

DATA=BASE.parent/'data-readiness'
OLD=DATA/'results/baseline001'


def jsonl(path):return [json.loads(s) for s in path.read_text().splitlines()]


def verify():
    verify_preflight()
    freeze=read(BASE/'process/experiment-source-freeze001.json')
    assert all(digest(ROOT/p)==h for p,h in freeze['source_sha256'].items())
    old=read(DATA/'process/baseline-source-freeze001.json')
    assert all(digest(ROOT/p)==h for p,h in old['source_sha256'].items())
    return freeze


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.manual_seed(2801)
    cv2.setNumThreads(1);os.nice(5)
    assert read(BASE/'process/qualification002/qualification.json')['passed']
    assert read(OLD/'runtime.json')['completed_normally']
    assert shutil.disk_usage(ROOT/'.cache').free>=4*1024**3
    prepared=read(DATA/'process/preparation002/manifest.json')
    old_manifest=jsonl(OLD/'prediction_manifest.jsonl')
    rows=jsonl(OLD/'per_sequence.jsonl');old_frames=jsonl(OLD/'per_frame.jsonl')
    assert prepared['completed'] and len(prepared['views'])==8
    assert (len(old_manifest),len(rows),len(old_frames))==(16,64,1024)
    out=BASE/'results/eval001';out.mkdir(parents=True,exist_ok=False)
    assets=owned_cache('eval001');assets.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();normal=False;calls=[0]
    counts=dict(views=0,reused_baseline_arrays=0,D_center_outputs=0,D_network_forwards=0,
        F0_images=0,GT_metric_bidirectional_pairs=0,new_output_rows=0,new_frame_rows=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify(),
        parameters_pipeline=647311,seeds=[0,1],CPU_threads=2,GPU=False,
        SDSD_training_updates=0,official_test_opened=False,independent_final=False))
    (out/'per_sequence.jsonl').write_text((OLD/'per_sequence.jsonl').read_text())
    (out/'per_frame.jsonl').write_text((OLD/'per_frame.jsonl').read_text())
    try:
        net,inference,provenance=load_reference();write(out/'D-weight.json',provenance)
        hook=net.register_forward_pre_hook(lambda m,args:calls.__setitem__(0,calls[0]+1))
        spatial={}
        for seed in (0,1):
            spatial[seed],provenance=load_spatial(seed)
            spatial[seed].eval().requires_grad_(False)
            write(out/f'F0-seed{seed}.json',provenance)
        with torch.inference_mode():
            for item in prepared['views']:
                scene,view,domain=item['scene'],item['view'],item['domain']
                path=ROOT/item['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
                assert digest(path)==item['sha256']
                with np.load(path,allow_pickle=False) as bundle:
                    low=bundle['input'].copy();gt=bundle['gt'].copy()
                assert low.dtype==gt.dtype==np.uint8 and low.shape==gt.shape==tuple(item['input_shape'])
                target=gt.astype(np.float32);references=[]
                for t in range(1,16):
                    flow,mask=half_forward_backward(target[t-1],target[t]);references.append((flow,mask))
                    counts['GT_metric_bidirectional_pairs']+=1
                tensor=torch.from_numpy(low.transpose(0,3,1,2).copy().astype(np.float32)/255)
                pre={mode:denoise(net,inference,tensor,mode) for mode in ('window','self')}
                counts['D_center_outputs']+=32
                for seed in (0,1):
                    key=f'seed{seed}-{scene}-{view}'
                    old_item=next(m for m in old_manifest if m['key']==key)
                    old_path=ROOT/old_item['path']
                    assert old_path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
                    assert digest(old_path)==old_item['sha256']
                    with np.load(old_path,allow_pickle=False) as bundle:
                        assert np.array_equal(bundle['input'],low) and np.array_equal(bundle['gt'],target)
                        f0=bundle['F0'].copy()
                    assert np.isfinite(f0).all() and f0.min()>=0 and f0.max()<=255
                    counts['reused_baseline_arrays']+=1
                    append(out/'reused-baseline-manifest.jsonl',old_item)
                    enhanced=torch.from_numpy(f0.transpose(0,3,1,2).copy()/255)
                    values={}
                    for mode in ('window','self'):
                        raw=torch.stack([spatial[seed](frame[None])[0] for frame in pre[mode]])
                        append(out/'pre-F0-raw-ranges.jsonl',dict(key=key,mode=mode,minimum=float(raw.min()),
                            maximum=float(raw.max()),outside_fraction=float(((raw<0)|(raw>1)).float().mean())))
                        values['pre_'+mode]=raw.clamp(0,1).numpy().transpose(0,2,3,1).copy()*255
                        counts['F0_images']+=16
                        values['post_'+mode]=denoise(net,inference,enhanced,mode).numpy().transpose(0,2,3,1).copy()*255
                        counts['D_center_outputs']+=16
                    path=assets/(key+'.npz');np.savez(path,**values)
                    append(out/'prediction_manifest.jsonl',dict(key=key,scene=scene,view=view,domain=domain,seed=seed,
                        path=str(path.relative_to(ROOT)),sha256=digest(path),bytes=path.stat().st_size,
                        arrays=list(values),source_view=item,old_prediction=old_item['path']))
                    for arm in NEW:
                        assert np.isfinite(values[arm]).all()
                        summary,frames=evaluate(values[arm],target,[r[0] for r in references],[r[1] for r in references])
                        for f in frames:
                            f['PSNR_ceiling_applied']=f['psnr_rgb']>=120
                            f['psnr_rgb']=min(f['psnr_rgb'],120.)
                        assert all(f['temporal_error'] is not None for f in frames[1:])
                        summary['psnr_rgb']=float(np.mean([f['psnr_rgb'] for f in frames]))
                        assert all(np.isfinite(v) for v in summary.values())
                        row=dict(key=key,scene=scene,view=view,domain=domain,seed=seed,arm=arm,**summary)
                        rows.append(row);append(out/'per_sequence.jsonl',row)
                        for f in frames:append(out/'per_frame.jsonl',dict(key=key,scene=scene,view=view,domain=domain,seed=seed,arm=arm,**f))
                        counts['new_output_rows']+=1;counts['new_frame_rows']+=16
                    counts['D_network_forwards']=calls[0]
                    append(out/'progress.jsonl',dict(at=stamp(),seconds=time.perf_counter()-start,**counts))
                    print(dict(at=stamp(),scene=scene,view=view,seed=seed,seconds=time.perf_counter()-start,**counts),flush=True)
                counts['views']+=1
        hook.remove()
        assert counts==dict(views=8,reused_baseline_arrays=16,D_center_outputs=768,D_network_forwards=3072,
            F0_images=512,GT_metric_bidirectional_pairs=120,new_output_rows=64,new_frame_rows=1024),counts
        summarize(rows,out);verify();assert not torch.cuda.is_initialized();normal=True
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-start,optimization_updates=0,GPU=False,
            timing_includes_metrics_IO_not_deployment=True,**counts))


if __name__=='__main__':main()
