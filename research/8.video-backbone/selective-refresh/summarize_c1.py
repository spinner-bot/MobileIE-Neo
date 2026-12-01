"""Twenty preregistered quality gates, plus actual halo/readout Conv investment."""
from io_c1 import stamp, write

ARMS = ('F0', 'F0_FB', 'F0_DIS', 'body_delta', 'body_cycle', 'rgb_delta')
REFERENCES = ('F0', 'F0_FB', 'F0_DIS', 'body_cycle', 'rgb_delta')


def summarize(rows, work, out):
    assert len(rows) == 96 and len(work) == 32
    means, gates = [], []
    for seed in (0, 1):
        for domain in ('SYN', 'ND'):
            groups = {}
            for arm in ARMS:
                part = [r for r in rows if (r['seed'], r['domain'], r['arm']) == (seed, domain, arm)]
                assert len(part) == 4
                groups[arm] = {r['draw']: r for r in part}
                means.append(dict(seed=seed, domain=domain, arm=arm,
                    **{m: sum(r[m] for r in part)/4 for m in ('psnr_rgb','ssim_rgb','edge_mae','flicker','temporal_error')}))
            average = {r['arm']: r for r in means if (r['seed'], r['domain']) == (seed, domain)}
            for ref, limit in zip(REFERENCES, (.90, 1.05, 1.05, .95, .95)):
                assert groups['body_delta'].keys() == groups[ref].keys()
                diff = average['body_delta']['psnr_rgb']-average[ref]['psnr_rgb']
                worst = min(groups['body_delta'][key]['psnr_rgb']-groups[ref][key]['psnr_rgb'] for key in groups[ref])
                ratio = average['body_delta']['temporal_error']/average[ref]['temporal_error']
                gates.append(dict(seed=seed, domain=domain, reference=ref, PSNR_delta=diff,
                    worst_window_PSNR_delta=worst, Etemp_ratio=ratio, Etemp_limit=limit,
                    passed=diff >= -.05 and worst >= -.50 and ratio <= limit))
    ratios = [w['Conv_MAC_ratio_to_F0'] for w in work if w['arm']=='body_delta']
    assert len(means)==24 and len(gates)==20 and len(ratios)==16
    quality = all(r['passed'] for r in gates)
    arithmetic = max(ratios) <= .65
    write(out/'means.json', means)
    write(out/'gates.json',dict(at=stamp(), comparisons=gates, quality_passed=quality,
        actual_patch_Conv_ratios=ratios, arithmetic_passed=arithmetic,
        eligible_complete_cost_registration=quality and arithmetic,
        established_novelty=False, actual_CPU_speed_measured=False, phone_measured=False, independent_final=False))
    text = ['# C1固定训练场景完整结果','',
        '重复八个训练场景抽样窗×两F0种子；非DEV、独立场景测试或手机。PSNR↑、Etemp↓。','',
        '|域|seed|输出|PSNR|SSIM|Etemp|','|---|---:|---|---:|---:|---:|']
    text += [f"|{r['domain']}|{r['seed']}|{r['arm']}|{r['psnr_rgb']:.6f}|{r['ssim_rgb']:.6f}|{r['temporal_error']:.6f}|" for r in means]
    text += ['', '|域|seed|body_delta参照|PSNR差|最差窗口差|Etemp比|限|通过|', '|---|---:|---|---:|---:|---:|---:|---|']
    text += [f"|{g['domain']}|{g['seed']}|{g['reference']}|{g['PSNR_delta']:+.6f}|{g['worst_window_PSNR_delta']:+.6f}|{g['Etemp_ratio']:.6f}|{g['Etemp_limit']:.2f}|{g['passed']}|" for g in gates]
    text += ['', f'质量={quality}；实际patch Conv比范围={min(ratios):.6f}–{max(ratios):.6f}；算术投资门={arithmetic}；允许另登记完整成本={quality and arithmetic}。',
             'Conv比不是CPU或手机速度；没有从本次混合质量执行耗时推断加速。']
    (out/'tables.md').write_text('\n'.join(text)+'\n')
