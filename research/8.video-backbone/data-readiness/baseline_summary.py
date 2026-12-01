"""All source/view/domain/seed contrasts, descriptive and without method gates."""
from baseline_io import stamp,write

ARMS=('input','F0','F0_FB','F0_DIS')
VIEWS=('native_crop','fullFOV_area')


def summarize(rows,out):
    assert len(rows)==64
    means=[]
    for seed in (0,1):
        for domain in ('indoor','outdoor'):
            for view in VIEWS:
                for arm in ARMS:
                    part=[r for r in rows if (r['seed'],r['domain'],r['view'],r['arm'])==(seed,domain,view,arm)]
                    assert len(part)==2
                    means.append(dict(seed=seed,domain=domain,view=view,arm=arm,sources=2,
                        **{m:sum(r[m] for r in part)/2 for m in ('psnr_rgb','ssim_rgb','edge_mae','flicker','temporal_error')}))
    contrasts=[]
    for ref in [r for r in means if r['arm']=='F0']:
        for arm in ('F0_FB','F0_DIS'):
            value=next(r for r in means if (r['seed'],r['domain'],r['view'],r['arm'])==(ref['seed'],ref['domain'],ref['view'],arm))
            contrasts.append(dict(seed=ref['seed'],domain=ref['domain'],view=ref['view'],candidate=arm,reference='F0',
                PSNR_delta=value['psnr_rgb']-ref['psnr_rgb'],SSIM_delta=value['ssim_rgb']-ref['ssim_rgb'],
                Etemp_ratio=value['temporal_error']/ref['temporal_error']))
    paired=[]
    for r in rows:
        if r['arm'] not in ('F0_FB','F0_DIS'):continue
        ref=next(s for s in rows if (s['seed'],s['scene'],s['view'],s['arm'])==(r['seed'],r['scene'],r['view'],'F0'))
        paired.append(dict(seed=r['seed'],domain=r['domain'],scene=r['scene'],view=r['view'],candidate=r['arm'],
            PSNR_delta=r['psnr_rgb']-ref['psnr_rgb'],SSIM_delta=r['ssim_rgb']-ref['ssim_rgb'],
            Etemp_ratio=r['temporal_error']/ref['temporal_error']))
    assert (len(means),len(contrasts),len(paired))==(32,16,32)
    write(out/'means.json',means)
    write(out/'contrasts.json',dict(at=stamp(),mean_contrasts=contrasts,paired_source_view_seed=paired,
        registered_success_gates=False,scope='Four official training sources; related views and repeated model seeds, not independent final or SOTA victory'))
    text=['# SDSD固定来源零更新参照','',
        '四官方train来源、各首16帧、两个相关视图；零SDSD更新/零未来，非官方test或自然动态认证。input是未增强数据控制。','',
        '|域|视图|seed|输出|PSNR|SSIM|Etemp|','|---|---|---:|---|---:|---:|---:|']
    text += [f"|{r['domain']}|{r['view']}|{r['seed']}|{r['arm']}|{r['psnr_rgb']:.6f}|{r['ssim_rgb']:.6f}|{r['temporal_error']:.6f}|" for r in means]
    text += ['', '|域|视图|seed|post对F0|PSNR差|SSIM差|Etemp比|','|---|---|---:|---|---:|---:|---:|']
    text += [f"|{r['domain']}|{r['view']}|{r['seed']}|{r['candidate']}|{r['PSNR_delta']:+.6f}|{r['SSIM_delta']:+.6f}|{r['Etemp_ratio']:.6f}|" for r in contrasts]
    text += ['', '全部结果为描述性固定基线迁移；没有事后方法门、置信区间、手机或完整CPU速度结论。较暗input的低时间误差不等于增强成功。']
    (out/'tables.md').write_text('\n'.join(text)+'\n')
