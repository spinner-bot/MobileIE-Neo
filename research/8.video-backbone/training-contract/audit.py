"""Saved-weight coordinate audit, no model forwards, optimizer or pixel loading."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
sys.path.insert(0,str(ROOT/'research/4.temporal-consistency/scripts'))
from causal_reference_io_r75 import digest,write


def read(p):return json.loads(Path(p).read_text())


def stats(value):
    return dict(shape=list(value.shape),L2=float(value.float().norm()),maximum_absolute=float(value.abs().max()))


def first_dictionary(state):
    prefix='head.block1.0.';raw=[];normalized=[]
    for name in ('conv','conv1','conv2','conv_crossh','conv_crossv'):
        weight=state[prefix+name+'.weight'];h,w=weight.shape[-2:]
        padded=F.pad(weight,((5-w)//2,(5-w)//2,(5-h)//2,(5-h)//2))
        bn=prefix+name+'_bn.0.'
        scale=state[bn+'weight']/(state[bn+'running_var']+1e-5).sqrt()
        raw.append(padded);normalized.append(padded*scale[:,None,None,None])
    dictionary=torch.cat(raw+normalized).flatten(1)
    compression=state[prefix+'conv_out.weight'].flatten(1)
    assert dictionary.shape==(480,75) and compression.shape==(12,480)
    effective=(compression@dictionary).reshape(12,3,5,5)
    norms=dictionary.norm(dim=1)
    return effective,dict(rows=480,kernel_coordinates_per_row=75,
        BN_epsilon=1e-5,BN_running_statistics_only=True,
        dictionary_row_L2_percentiles={str(q):float(torch.quantile(norms,q/100)) for q in (0,25,50,75,95,100)},
        first12_original_branch_row_L2=norms[:12].tolist(),compression=stats(compression),
        dictionary=stats(dictionary),actual_training_forward_calls=0)


def load(path,expected):
    assert path.resolve().is_relative_to('/data/Users/zrh') and digest(path)==expected
    record=torch.load(path,map_location='cpu',weights_only=True)
    state=record.get('state_dict',record)
    assert all(isinstance(v,torch.Tensor) and torch.isfinite(v).all() for v in state.values())
    return state


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out=BASE/'results/audit001';out.mkdir(parents=True,exist_ok=False)
    source=read(BASE/'process/source-freeze001.json')
    assert all(digest(ROOT/p)==h for p,h in source['source_sha256'].items())
    lr,b1,b2,steps=1e-5,.9,.999,512
    t=np.arange(1,steps+1,dtype=np.float64);r=b1*b1/b2
    c=np.sqrt(1-b2**t)/(1-b1**t)*(1-b1)/np.sqrt(1-b2)*np.sqrt((1-r**t)/(1-r))
    assert np.isfinite(c).all() and abs(c[0]-1)<1e-12
    coordinate_bound=float(lr*c.sum());past_bound=float(np.sqrt(1800)*coordinate_bound)
    budget=dict(steps=steps,learning_rate=lr,beta1=b1,beta2=b2,epsilon=1e-8,weight_decay=0,
        first_step_C=float(c[0]),final_step_C=float(c[-1]),sum_C=float(c.sum()),
        per_coordinate_total_absolute_update_upper_bound=coordinate_bound,
        zero_past_1800_coefficient_L2_upper_bound=past_bound,
        real_arithmetic_Cauchy_bound_not_FP32_bitwise_guarantee=True,optimizer_simulations=0)
    records=[];official=ROOT/'MobileIE/pretrain/lolv1_best_slim.pkl'
    official_sha='d40a930fbc0435f47ce08dda17b1c630b86a501be9423b8f48dab14722fb5548'
    state=load(official,official_sha)
    records.append(dict(stage='official',path=str(official.relative_to(ROOT)),sha256=official_sha,
        first_kernel=stats(state['head.block1.0.weight'])))
    with torch.no_grad():
        for stage,marker_name in [('R41','expanded_fp32-step4000.json'),('R44','square_mse-step4000.json')]:
            for seed in (0,1):
                marker_path=ROOT/f'research/4.temporal-consistency/results/exploration-r{41 if stage=="R41" else 44}-stage{2 if stage=="R41" else 1:03d}-seed{seed}'/marker_name
                marker=read(marker_path)
                expanded=load(ROOT/marker['training_path'],marker['training_sha256'])
                deployed=load(ROOT/marker['path'],marker['sha256'])
                effective,dictionary=first_dictionary(expanded)
                difference=effective-deployed['head.block1.0.weight']
                assert torch.isfinite(difference).all()
                record=dict(stage=stage,seed=seed,marker=str(marker_path.relative_to(ROOT)),marker_sha256=digest(marker_path),
                    training_path=marker['training_path'],training_sha256=marker['training_sha256'],
                    deployment_path=marker['path'],deployment_sha256=marker['sha256'],
                    raw_first_branch=stats(expanded['head.block1.0.conv.weight']),
                    deployed_first_kernel=stats(deployed['head.block1.0.weight']),
                    first_dictionary=dictionary,assembled_vs_saved_kernel_max_abs=float(difference.abs().max()),
                    assembled_vs_saved_kernel_relative_L2=float(difference.norm()/deployed['head.block1.0.weight'].norm()),
                    first_FSTS_scalar_product=float(deployed['head.weight1']*deployed['head.weight2']))
                if stage=='R44':
                    norm=record['deployed_first_kernel']['L2']
                    example=float(np.sqrt(2)/3*norm)
                    record.update(equal_three_frame_average_past_kernel_L2_example=example,
                        example_to_bound_ratio=example/past_bound,budget_bound_to_current_kernel_ratio=past_bound/norm)
                records.append(record)
    assert len(records)==5
    assert all(digest(ROOT/p)==h for p,h in source['source_sha256'].items())
    now=datetime.now(timezone(timedelta(hours=8))).isoformat()
    write(out/'audit.json',dict(at=now,source_freeze=source,checkpoint_files_read=9,records=records,
        Adam_coordinate_budget=budget,new_images=0,new_model_forwards=0,new_optimizer_steps=0,GPU=False,
        limitations='Coordinate budget and dictionary statistics do not prove output influence, a useful optimum, unique failure cause, or a successful equalized model. NT1 and all old STOPs unchanged.'))
    print(dict(at=now,budget=budget,records=[{k:v for k,v in r.items() if k in ['stage','seed','deployed_first_kernel','assembled_vs_saved_kernel_max_abs','example_to_bound_ratio']} for r in records]),flush=True)


if __name__=='__main__':main()
