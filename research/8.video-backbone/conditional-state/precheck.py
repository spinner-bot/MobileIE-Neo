"""Fixed four-window learnability gate; no RGB adaptation or selection."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import time
import traceback

from cf_io import BASE,ROOT,append,cache,digest,identity,read,stamp,unit,verify,write
from cf_core import FeatureModel,clean_label,marginal_nll
from cf_data import Pool8
from motion_transport_r74 import load_spatial
import cv2
import numpy as np
import torch


def statistics(mean,variance,label):
    error=(mean-label).square();standard=error/variance
    return dict(NLL=float(marginal_nll(mean,variance,label)),MSE=float(error.mean()),
        mean_variance=float(variance.mean()),standardized_squared_error=float(standard.mean()),
        coverage_one_sigma=float((standard<=1).float().mean()),
        coverage_1_96_sigma=float((standard<=1.96**2).float().mean()))


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);os.nice(5)
    assert read(BASE/'process/pretrain001/runtime.json')['completed_normally']
    out=BASE/'results/precheck001';out.mkdir(parents=True,exist_ok=False)
    assets=cache('precheck001');assets.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();normal=False
    counts=dict(observation_encoder_images=0,label_encoder_images=0,G_images=0,optimizer_updates=0)
    write(out/'config.json',dict(at=stamp(),process=identity(),source_freeze=verify('pretrain'),
        sampling_seed=1990,data_steps=[38000,38002,38004,38006],checkpoint='unique final256',
        RGB_task_evaluation=False,uncertainty_calibration_claim=False))
    try:
        pool=Pool8();batches=[pool.batch(1990,38000+2*i) for i in range(4)]
        for i,(low,target,meta) in enumerate(batches):
            assert meta['source']=='davis_synthetic'
            p=assets/f'window{i}-input-GT.npz'
            np.savez_compressed(p,input=low.numpy(),GT=target.numpy())
            append(out/'asset-manifest.jsonl',dict(window=i,kind='input-GT',source=meta,
                path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size))
        checkpoints=[read_line for read_line in
            (read_json(line) for line in (BASE/'process/pretrain001/final-manifest.jsonl').read_text().splitlines())]
        rows=[];gates=[]
        with torch.inference_mode():
            for seed in (0,1):
                original,provenance=load_spatial(seed);scale=unit(seed);models={}
                for route in ('current','temporal'):
                    item=next(v for v in checkpoints if v['seed']==seed and v['route']==route)
                    p=ROOT/item['path'];assert digest(p)==item['sha256']
                    state=torch.load(p,map_location='cpu',weights_only=True)
                    assert state['seed']==seed and state['route']==route and state['step']==256 and state['unit']==scale
                    net=FeatureModel(original,scale).eval();net.predictor.load_state_dict(state['predictor'],strict=True)
                    models[route]=net
                for i,(low,target,meta) in enumerate(batches):
                    z=models['current'].encode(low);label=clean_label(models['current'],target,'SYN')
                    counts['observation_encoder_images']+=8;counts['label_encoder_images']+=8
                    stats={'baseline':statistics(z,torch.ones_like(z),label)}
                    arrays=dict(observed=z.numpy(),target=label.numpy())
                    for route,net in models.items():
                        mean,var=net.distribution(z,route)
                        assert torch.isfinite(mean).all() and torch.isfinite(var).all() and (var>=net.floor).all()
                        stats[route]=statistics(mean,var,label);counts['G_images']+=8
                        arrays[f'{route}_mean']=mean.numpy();arrays[f'{route}_variance']=var.numpy()
                    row=dict(seed=seed,window=i,source=meta,statistics=stats);rows.append(row)
                    append(out/'windows.jsonl',row)
                    p=assets/f'seed{seed}-window{i}-latents.npz';np.savez_compressed(p,**arrays)
                    append(out/'asset-manifest.jsonl',dict(seed=seed,window=i,kind='latents',
                        path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size))
                selected=[r for r in rows if r['seed']==seed]
                baseline={key:float(np.mean([r['statistics']['baseline'][key] for r in selected])) for key in ('NLL','MSE')}
                for route in ('current','temporal'):
                    values={key:float(np.mean([r['statistics'][route][key] for r in selected])) for key in stats[route]}
                    ratio=values['MSE']/baseline['MSE']
                    gates.append(dict(seed=seed,route=route,baseline=baseline,statistics=values,MSE_ratio=ratio,
                        NLL_lower=values['NLL']<baseline['NLL'],MSE_passed=ratio<=.95,
                        passed=values['NLL']<baseline['NLL'] and ratio<=.95))
        assert counts==dict(observation_encoder_images=64,label_encoder_images=64,G_images=128,optimizer_updates=0)
        write(out/'gates.json',dict(at=stamp(),comparisons=gates,all_four_passed=all(g['passed'] for g in gates),
            gate_numbers_unchanged=True,independent_final_evidence=False))
        verify('pretrain');assert not torch.cuda.is_initialized();normal=True
        print(dict(all_four_passed=all(g['passed'] for g in gates),gates=gates),flush=True)
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        write(out/'runtime.json',dict(at=stamp(),process=identity(),completed_normally=normal,
            seconds=time.perf_counter()-began,GPU=False,**counts))


def read_json(line):
    import json
    return json.loads(line)


if __name__=='__main__':main()
