"""Archive complete component failures, local positives, assets and retired identities."""
import json
from cf_io import BASE,ROOT,identity,read,stamp,verify,write


def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]


def main():
    data=BASE/'results/task001'
    assert read(data/'runtime.json')['completed_normally']
    assert read(BASE/'process/joint-chain001/runtime.json')['completed_normally']
    g=read(data/'gates.json');paired=read(data/'paired.json')
    analysis=dict(at=stamp(),gates_passed=g['passed_count'],gates_total=len(g['gates']),by_kind={})
    for kind in ('spatial','history','moment','strong'):
        part=[r for r in g['gates'] if r['kind']==kind]
        points=[r for r in paired if r['kind']==kind]
        analysis['by_kind'][kind]=dict(comparisons=len(part),passed=sum(r['passed'] for r in part),
            mean_quality_passed=sum(r['PSNR_delta']>=r['required_mean_PSNR_delta'] for r in part),
            worst_quality_passed=sum(r['worst_window_PSNR_delta']>=r['required_worst_PSNR_delta'] for r in part),
            temporal_requirement_applicable=kind!='spatial',
            temporal_passed=None if kind=='spatial' else sum(r['Etemp_ratio']<=r['required_Etemp_ratio'] for r in part),
            PSNR_delta_range=[min(r['PSNR_delta'] for r in part),max(r['PSNR_delta'] for r in part)],
            worst_window_delta_range=[min(r['worst_window_PSNR_delta'] for r in part),max(r['worst_window_PSNR_delta'] for r in part)],
            Etemp_ratio_range=[min(r['Etemp_ratio'] for r in part),max(r['Etemp_ratio'] for r in part)],
            paired_windows=len(points),local_joint_nonworse=sum(r['PSNR_delta']>=0 and r['Etemp_ratio']<=1 for r in points))
    windows=lines(data/'window-manifest.jsonl')
    analysis['source_scope']={d:dict(draws=sum(r['domain']==d for r in windows),
        scenes=sorted({r['scene'] for r in windows if r['domain']==d})) for d in ('SYN','ND')}
    analysis['group_history']= [r for r in g['gates'] if r['kind']=='history']
    analysis['group_moment']= [r for r in g['gates'] if r['kind']=='moment']
    analysis['not_independent_or_final']=True
    write(data/'analysis.json',analysis)
    jobs=[]
    for config in ('process/pre-chain001/config.json','process/pretrain001/config.json',
        'results/precheck001/config.json','process/joint-chain001/config.json','process/joint001/config.json','results/task001/config.json'):
        old=read(BASE/config)['process']
        try:current=identity(old['pid'])
        except FileNotFoundError:current=None
        same=current is not None and current['start_ticks']==old['start_ticks']
        assert not same or current['state']=='Z'
        jobs.append(dict(source=config,original=old,current=current,original_identity_terminal=True))
    manifest_paths=('process/pretrain001/final-manifest.jsonl','results/precheck001/asset-manifest.jsonl',
        'process/joint001/final-manifest.jsonl','results/task001/window-manifest.jsonl','results/task001/prediction-manifest.jsonl')
    assets=[r for name in manifest_paths for r in lines(BASE/name)]
    for r in assets:
        p=ROOT/r['path'];assert p.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
        assert p.stat().st_size==r['bytes']
    verify('qualification');verify('pretrain');verify('joint')
    write(BASE/'process/terminal001.json',dict(at=stamp(),jobs=jobs,all_jobs_terminal=True,
        source_freezes_verified=True,assets_entries=len(assets),assets_bytes=sum(r['bytes'] for r in assets),
        scientific_retries=0,total_CF1_updates=5120,total_G_sample_frames=40960,
        artificial_discarded_updates_separate=6,GPU=False,sealed_test_opened=False,
        decision='STOP fixed CF1 configuration and registered local rescues; no formal/DEV/mobile escalation',
        paper_goal_achieved=False,goal_remains_active=True))
    print(analysis['by_kind']);print(analysis['source_scope'])


if __name__=='__main__':main()
