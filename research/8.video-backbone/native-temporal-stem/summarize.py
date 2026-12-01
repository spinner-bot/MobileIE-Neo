"""Preregistered spatial, independent-history and strong-post necessary comparisons."""
from study_io import write

ARMS=('F0','F0_FB','F0_DIS','plain','plain_FB','plain_DIS','self','self_FB','self_DIS','causal','causal_current')
METRICS=('psnr_rgb','ssim_rgb','edge_mae','flicker','temporal_error')
COMPARISONS=[('spatial',c,'F0') for c in ('plain','self','causal_current')]+[
    ('history','causal',r) for r in ('self','causal_current')]+[
    ('strong','causal',m+'_'+p) for m in ('F0','plain','self') for p in ('FB','DIS')]


def summarize(rows,out):
    assert len(rows)==352
    means=[];gates=[];paired=[]
    for domain in ('SYN','ND'):
        for seed in (0,1):
            group=[r for r in rows if r['domain']==domain and r['seed']==seed]
            for arm in ARMS:
                part=[r for r in group if r['arm']==arm];assert len(part)==8
                means.append(dict(domain=domain,seed=seed,arm=arm,windows=8,
                    **{m:sum(r[m] for r in part)/8 for m in METRICS}))
            for kind,candidate,reference in COMPARISONS:
                differences=[]
                for a in [r for r in group if r['arm']==candidate]:
                    b=next(r for r in group if r['window']==a['window'] and r['arm']==reference)
                    d=dict(domain=domain,seed=seed,window=a['window'],scene=a['scene'],kind=kind,
                        candidate=candidate,reference=reference,PSNR_delta=a['psnr_rgb']-b['psnr_rgb'],
                        SSIM_delta=a['ssim_rgb']-b['ssim_rgb'],Etemp_ratio=a['temporal_error']/b['temporal_error'])
                    paired.append(d);differences.append(d['PSNR_delta'])
                a=next(r for r in means if (r['domain'],r['seed'],r['arm'])==(domain,seed,candidate))
                b=next(r for r in means if (r['domain'],r['seed'],r['arm'])==(domain,seed,reference))
                delta=a['psnr_rgb']-b['psnr_rgb'];ratio=a['temporal_error']/b['temporal_error']
                required_delta,required_worst,required_ratio=(-.10,-.75,None) if kind=='spatial' else (-.05,-.50,.95 if kind=='history' else .90)
                passed=delta>=required_delta and min(differences)>=required_worst and (required_ratio is None or ratio<=required_ratio)
                gates.append(dict(domain=domain,seed=seed,kind=kind,candidate=candidate,reference=reference,
                    PSNR_delta=delta,worst_window_PSNR_delta=min(differences),Etemp_ratio=ratio,
                    required_mean_PSNR_delta=required_delta,required_worst_PSNR_delta=required_worst,
                    required_Etemp_ratio=required_ratio,passed=passed))
    assert (len(means),len(gates),len(paired))==(44,44,352)
    write(out/'means.json',means);write(out/'paired.json',paired)
    write(out/'gates.json',dict(passed=all(g['passed'] for g in gates),passed_count=sum(g['passed'] for g in gates),
        gates=gates,scope='Fixed512 exploratory training-source pilot; not general impossibility or established method'))
    lines=['# NT1完整固定预实验','', '两F0起点/共同训练批，16 T8训练场景抽样窗；非独立DEV或论文方法。','',
        '|域|seed|臂|PSNR|SSIM|Etemp|','|---|---:|---|---:|---:|---:|']
    lines += [f"|{r['domain']}|{r['seed']}|{r['arm']}|{r['psnr_rgb']:.6f}|{r['ssim_rgb']:.6f}|{r['temporal_error']:.6f}|" for r in means]
    lines += ['', '|域|seed|类型|比较|PSNR差|最差窗|E比|通过|','|---|---:|---|---|---:|---:|---:|---|']
    lines += [f"|{r['domain']}|{r['seed']}|{r['kind']}|{r['candidate']}/{r['reference']}|{r['PSNR_delta']:+.6f}|{r['worst_window_PSNR_delta']:+.6f}|{r['Etemp_ratio']:.6f}|{r['passed']}|" for r in gates]
    (out/'tables.md').write_text('\n'.join(lines)+'\n')
