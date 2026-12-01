"""Complete descriptive comparisons, without post-hoc method success gates."""
from nr_io import stamp,write

OLD=('input','F0','F0_FB','F0_DIS')
NEW=('pre_window','pre_self','post_window','post_self')
ARMS=OLD+NEW
METRICS=('psnr_rgb','ssim_rgb','edge_mae','flicker','temporal_error')
VIEWS=('native_crop','fullFOV_area')


def comparisons(rows,group_keys):
    result=[]
    for candidate in NEW:
        for reference in ('F0','F0_FB','F0_DIS'):
            for a in [r for r in rows if r['arm']==candidate]:
                b=next(r for r in rows if r['arm']==reference and all(r[k]==a[k] for k in group_keys))
                result.append(dict(**{k:a[k] for k in group_keys},candidate=candidate,reference=reference,
                    PSNR_delta=a['psnr_rgb']-b['psnr_rgb'],SSIM_delta=a['ssim_rgb']-b['ssim_rgb'],
                    Etemp_ratio=a['temporal_error']/b['temporal_error']))
    for position in ('pre','post'):
        for a in [r for r in rows if r['arm']==position+'_window']:
            b=next(r for r in rows if r['arm']==position+'_self' and all(r[k]==a[k] for k in group_keys))
            result.append(dict(**{k:a[k] for k in group_keys},candidate=a['arm'],reference=b['arm'],
                PSNR_delta=a['psnr_rgb']-b['psnr_rgb'],SSIM_delta=a['ssim_rgb']-b['ssim_rgb'],
                Etemp_ratio=a['temporal_error']/b['temporal_error']))
    return result


def summarize(rows,out):
    assert len(rows)==128
    means=[]
    for domain in ('indoor','outdoor'):
        for view in VIEWS:
            for seed in (0,1):
                for arm in ARMS:
                    part=[r for r in rows if (r['domain'],r['view'],r['seed'],r['arm'])==(domain,view,seed,arm)]
                    assert len(part)==2
                    means.append(dict(domain=domain,view=view,seed=seed,arm=arm,sources=2,
                        future_frames=2 if arm.endswith('window') else 0,
                        **{m:sum(r[m] for r in part)/2 for m in METRICS}))
    pair=comparisons(rows,('domain','scene','view','seed'))
    group=comparisons(means,('domain','view','seed'))
    assert (len(means),len(pair),len(group))==(64,224,112)
    write(out/'means.json',means)
    write(out/'contrasts.json',dict(at=stamp(),mean_contrasts=group,paired_source_view_seed=pair,
        registered_success_gates=False,known_reference_not_original_method=True))
    lines=['# 固定SDSD已知视频去噪参照','',
        '四官方train来源/两相关视图/两重复F0seed；D为单一paper-v1.0。window两未来，self零未来；不是同延迟SOTA或独立最终。','',
        '|域|视图|seed|臂|未来帧|PSNR|SSIM|Etemp|','|---|---|---:|---|---:|---:|---:|---:|']
    lines += [f"|{r['domain']}|{r['view']}|{r['seed']}|{r['arm']}|{r['future_frames']}|{r['psnr_rgb']:.6f}|{r['ssim_rgb']:.6f}|{r['temporal_error']:.6f}|" for r in means]
    lines += ['', '|域|视图|seed|候选/参照|PSNR差|SSIM差|Etemp比|','|---|---|---:|---|---:|---:|---:|']
    lines += [f"|{r['domain']}|{r['view']}|{r['seed']}|{r['candidate']}/{r['reference']}|{r['PSNR_delta']:+.6f}|{r['SSIM_delta']:+.6f}|{r['Etemp_ratio']:.6f}|" for r in group]
    lines += ['', '全部比较为描述性，不设置事后方法门；静态/估计光流指标不替代视频感知、真实传感器GT或手机部署。']
    (out/'tables.md').write_text('\n'.join(lines)+'\n')
