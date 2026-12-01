"""All preregistered necessary gates, with every paired window retained."""
from tf_io import write

ARMS=('F0','F0_FB','F0_DIS','square_spatial','square_spatial_FB','square_spatial_DIS',
    'factor_spatial','factor_spatial_FB','factor_spatial_DIS','square_causal','square_current','square_zero',
    'factor_causal','factor_current','factor_zero','factor_square')
METRICS=('psnr_rgb','ssim_rgb','edge_mae','flicker','temporal_error')
COMPARISONS=[('spatial',c,'F0') for c in ('square_spatial','factor_spatial','square_current','factor_current')]+[
    ('history','factor_causal',r) for r in ('factor_spatial','factor_current')]+[
    ('displacement','factor_causal','factor_zero')]+[
    ('readout','factor_causal',r) for r in ('square_causal','factor_square')]+[
    ('strong','factor_causal',b+'_'+p) for b in ('F0','square_spatial','factor_spatial') for p in ('FB','DIS')]


def summarize(rows,out):
    assert len(rows)==512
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
                dq,worst,er=(-.10,-.75,None) if kind=='spatial' else (-.05,-.50,
                    dict(history=.95,displacement=.98,readout=.98,strong=.90)[kind])
                gates.append(dict(domain=domain,seed=seed,kind=kind,candidate=candidate,reference=reference,
                    PSNR_delta=delta,worst_window_PSNR_delta=min(differences),Etemp_ratio=ratio,
                    required_mean_PSNR_delta=dq,required_worst_PSNR_delta=worst,required_Etemp_ratio=er,
                    passed=delta>=dq and min(differences)>=worst and (er is None or ratio<=er)))
    assert (len(means),len(gates),len(paired))==(64,60,480)
    write(out/'means.json',means);write(out/'paired.json',paired)
    write(out/'gates.json',dict(passed=all(r['passed'] for r in gates),passed_count=sum(r['passed'] for r in gates),
        gates=gates,scope='Fixed TF1 finite training-source pilot; not independent final or established novelty'))
    lines=['# TF1全部固定预实验','','所有域/seed/窗口；不是独立最终或已成立的方法。','',
        '|域|seed|臂|PSNR|SSIM|Etemp|','|---|---:|---|---:|---:|---:|']
    lines += [f"|{r['domain']}|{r['seed']}|{r['arm']}|{r['psnr_rgb']:.6f}|{r['ssim_rgb']:.6f}|{r['temporal_error']:.6f}|" for r in means]
    lines += ['', '|域|seed|类型|比较|PSNR差|最差窗|E比|通过|','|---|---:|---|---|---:|---:|---:|---|']
    lines += [f"|{r['domain']}|{r['seed']}|{r['kind']}|{r['candidate']}/{r['reference']}|{r['PSNR_delta']:+.6f}|{r['worst_window_PSNR_delta']:+.6f}|{r['Etemp_ratio']:.6f}|{r['passed']}|" for r in gates]
    (out/'tables.md').write_text('\n'.join(lines)+'\n')
