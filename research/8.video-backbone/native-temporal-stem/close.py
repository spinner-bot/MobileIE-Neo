"""Read complete pilot artifacts, source identities and final tensors; no forward."""
import collections
import json
from pathlib import Path

from study_io import BASE,ROOT,digest,identity,read,stamp,verify,write
import torch


def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]


def main():
    verify('training')
    source=BASE/'results/pilot001';train=BASE/'process/train001'
    assert all(read(p/'runtime.json')['completed_normally'] for p in [source,train,BASE/'process/chain001'])
    history=rows(train/'training.jsonl');assert len(history)==1024
    a=[r for r in history if r['seed']==0];b=[r for r in history if r['seed']==1]
    assert len(a)==len(b)==512 and all(x['source']==y['source'] and x['step']==y['step'] for x,y in zip(a,b))
    source_counts={kind:sorted({r['source']['video'] for r in a if r['source']['source']==kind}) for kind in ('davis_synthetic','olives_real')}
    weights=[]
    for r in rows(train/'final-manifest.jsonl'):
        path=ROOT/r['path'];assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo') and digest(path)==r['sha256']
        state=torch.load(path,map_location='cpu',weights_only=True)['state_dict']
        assert all(torch.isfinite(t).all() for t in state.values())
        weight=state['head.block1.0.weight']
        weights.append(dict(seed=r['seed'],mode=r['mode'],parameters=sum(v.numel() for v in state.values()),
            past_tap_L2=None if r['mode']=='plain' else float(weight[:,:6].norm()),
            current_tap_L2=float(weight[:,-3:].norm()),finite=True,forward_executed=False))
    assert len(weights)==6
    paired=read(source/'paired.json');gates=read(source/'gates.json');ranges=[]
    for candidate,reference in dict.fromkeys((r['candidate'],r['reference']) for r in paired):
        p=[r for r in paired if r['candidate']==candidate and r['reference']==reference]
        g=[r for r in gates['gates'] if r['candidate']==candidate and r['reference']==reference]
        assert len(p)==32 and len(g)==4
        ranges.append(dict(candidate=candidate,reference=reference,
            group_PSNR_delta_range=[min(r['PSNR_delta'] for r in g),max(r['PSNR_delta'] for r in g)],
            group_Etemp_ratio_range=[min(r['Etemp_ratio'] for r in g),max(r['Etemp_ratio'] for r in g)],
            source_window_seed_pairs=32,paired_PSNR_nonnegative=sum(r['PSNR_delta']>=0 for r in p),
            paired_Etemp_no_larger=sum(r['Etemp_ratio']<=1 for r in p),
            paired_joint_nonworse=sum(r['PSNR_delta']>=0 and r['Etemp_ratio']<=1 for r in p)))
    absent=[]
    for name,p in [('chain',read(BASE/'process/chain001/config.json')['process']),
        ('train',read(train/'config.json')['process']),('evaluate',read(source/'config.json')['process'])]:
        try:now=identity(p['pid']);gone=now['start_ticks']!=p['start_ticks']
        except FileNotFoundError:gone=True
        assert gone;absent.append(dict(stage=name,original=p,original_identity_absent=True))
    windows=rows(source/'window-manifest.jsonl')
    arrays=rows(source/'prediction_manifest.jsonl')
    assert all((ROOT/r['path']).exists() for r in arrays+windows)
    frame_rows=rows(source/'per_frame.jsonl')
    out=BASE/'results/analysis001';out.mkdir(exist_ok=False)
    write(out/'summary.json',dict(at=stamp(),analyzer_sha256=digest(__file__),source_freezes_unchanged=True,
        actually_shared_training_metadata=True,training_source_ids=source_counts,final_weights=weights,
        held_source_ids={d:sorted({r['scene'] for r in windows if r['domain']==d}) for d in ('SYN','ND')},
        comparisons=ranges,passed_gates_by_kind={k:sum(r['passed'] for r in gates['gates'] if r['kind']==k) for k in ('spatial','history','strong')},
        PSNR_ceiling_applied_frames=sum(r['PSNR_ceiling_applied'] for r in frame_rows),
        new_prediction_bytes=sum(r['bytes'] for r in arrays),held_input_bytes=sum(r['bytes'] for r in windows),
        runtime_identities=absent,new_model_forwards=0,posthoc_gates=False))
    verify('training')
    print(dict(training_sources={k:len(v) for k,v in source_counts.items()},weights=weights,ranges=ranges),flush=True)


if __name__=='__main__':main()
