"""Audit inherited and new parameter scales from saved weights only; no forward."""
from study_io import BASE,ROOT,digest,read,stamp,write
from motion_transport_r74 import load_spatial
import torch

NAMES=('head.block1.0.weight','head.block1.2.weight','head.weight1','head.weight2',
    'body.block1.weight','body.weight1','body.weight2')


def statistics(state):
    return {k:dict(shape=list(state[k].shape),L2=float(state[k].float().norm()),
        maximum_absolute=float(state[k].abs().max())) for k in NAMES}


def main():
    assert read(BASE/'process/train001/runtime.json')['completed_normally']
    assert read(BASE/'results/pilot001/runtime.json')['completed_normally']
    official=ROOT/'MobileIE/pretrain/lolv1_best_slim.pkl'
    assert digest(official)=='d40a930fbc0435f47ce08dda17b1c630b86a501be9423b8f48dab14722fb5548'
    records=[dict(name='official_LoL_slim',sha256=digest(official),statistics=statistics(torch.load(official,map_location='cpu',weights_only=True)))]
    for seed in (0,1):
        net,provenance=load_spatial(seed)
        records.append(dict(name=f'F0_seed{seed}',source=provenance,statistics=statistics(net.state_dict())))
    summaries=read(BASE/'results/analysis001/summary.json')
    ratios=[]
    for r in summaries['final_weights']:
        if r['mode']!='plain':
            ratios.append(dict(seed=r['seed'],mode=r['mode'],past_tap_L2=r['past_tap_L2'],
                current_tap_L2=r['current_tap_L2'],past_to_current_L2_ratio=r['past_tap_L2']/r['current_tap_L2']))
    write(BASE/'results/analysis001/initialization-scales.json',dict(at=stamp(),script_sha256=digest(__file__),
        source_weights=records,final_ratios=ratios,new_model_forwards=0,new_pixels=0,optimizer_updates=0,
        interpretation='Parameter norms are representation dependent, not calibrated output influence, causality or evidence that equalization rescues NT1. Old gates and fixed STOP unchanged.'))


if __name__=='__main__':main()
