"""Complete FP32-vs-QDQ numerical qualification; no claimed mobile speed."""
from dn_io import write

ARMS=('FP32','FP32_FB','FP32_DIS','INT8','INT8_FB','INT8_DIS')
METRICS=('psnr_rgb','ssim_rgb','edge_mae','flicker','temporal_error')


def summarize(rows,out):
    assert len(rows)==192
    means=[];gates=[];paired=[]
    for domain in ('SYN','ND'):
        for seed in (0,1):
            group=[r for r in rows if r['domain']==domain and r['seed']==seed]
            for arm in ARMS:
                part=[r for r in group if r['arm']==arm];assert len(part)==8
                means.append(dict(domain=domain,seed=seed,arm=arm,windows=8,
                    **{m:sum(r[m] for r in part)/8 for m in METRICS}))
            for suffix in ('','_FB','_DIS'):
                candidate,reference='INT8'+suffix,'FP32'+suffix;differences=[]
                for a in [r for r in group if r['arm']==candidate]:
                    b=next(r for r in group if r['window']==a['window'] and r['arm']==reference)
                    d=dict(domain=domain,seed=seed,window=a['window'],scene=a['scene'],
                        candidate=candidate,reference=reference,PSNR_delta=a['psnr_rgb']-b['psnr_rgb'],
                        SSIM_delta=a['ssim_rgb']-b['ssim_rgb'],Etemp_ratio=a['temporal_error']/b['temporal_error'])
                    paired.append(d);differences.append(d['PSNR_delta'])
                a=next(r for r in means if (r['domain'],r['seed'],r['arm'])==(domain,seed,candidate))
                b=next(r for r in means if (r['domain'],r['seed'],r['arm'])==(domain,seed,reference))
                delta=a['psnr_rgb']-b['psnr_rgb'];ratio=a['temporal_error']/b['temporal_error']
                gates.append(dict(domain=domain,seed=seed,candidate=candidate,reference=reference,
                    PSNR_delta=delta,worst_window_PSNR_delta=min(differences),Etemp_ratio=ratio,
                    passed=delta>=-.10 and min(differences)>=-.75 and ratio<=1.05))
    assert (len(means),len(gates),len(paired))==(24,12,96)
    write(out/'means.json',means);write(out/'paired.json',paired)
    write(out/'gates.json',dict(passed=all(r['passed'] for r in gates),passed_count=sum(r['passed'] for r in gates),
        gates=gates,scope='Static all-six-Conv S8S8 QDQ numerical qualification only; not mobile performance'))
    lines=['# DN1全部数值精度检查','','唯一QDQ profile，非手机速度或独立最终。','',
        '|域|seed|臂|PSNR|SSIM|Etemp|','|---|---:|---|---:|---:|---:|']
    lines += [f"|{r['domain']}|{r['seed']}|{r['arm']}|{r['psnr_rgb']:.6f}|{r['ssim_rgb']:.6f}|{r['temporal_error']:.6f}|" for r in means]
    lines += ['', '|域|seed|比较|PSNR差|最差窗|E比|通过|','|---|---:|---|---:|---:|---:|---|']
    lines += [f"|{r['domain']}|{r['seed']}|{r['candidate']}/{r['reference']}|{r['PSNR_delta']:+.6f}|{r['worst_window_PSNR_delta']:+.6f}|{r['Etemp_ratio']:.6f}|{r['passed']}|" for r in gates]
    (out/'tables.md').write_text('\n'.join(lines)+'\n')
