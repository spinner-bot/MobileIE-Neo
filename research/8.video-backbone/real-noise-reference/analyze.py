"""Range and paired-source accounting from complete fixed tables; no new scores."""
from nr_io import BASE,ROOT,digest,read,stamp,write


def main():
    source=BASE/'results/eval001'
    assert read(source/'runtime.json')['completed_normally']
    contrasts=read(source/'contrasts.json');rows=[]
    for candidate,reference in dict.fromkeys((r['candidate'],r['reference']) for r in contrasts['mean_contrasts']):
        a=[r for r in contrasts['mean_contrasts'] if (r['candidate'],r['reference'])==(candidate,reference)]
        b=[r for r in contrasts['paired_source_view_seed'] if (r['candidate'],r['reference'])==(candidate,reference)]
        assert len(a)==8 and len(b)==16
        rows.append(dict(candidate=candidate,reference=reference,mean_groups=8,source_view_seed_pairs=16,
            group_PSNR_delta_range=[min(r['PSNR_delta'] for r in a),max(r['PSNR_delta'] for r in a)],
            group_Etemp_ratio_range=[min(r['Etemp_ratio'] for r in a),max(r['Etemp_ratio'] for r in a)],
            paired_PSNR_nonnegative=sum(r['PSNR_delta']>=0 for r in b),
            paired_Etemp_no_larger=sum(r['Etemp_ratio']<=1 for r in b),
            paired_joint_nonworse=sum(r['PSNR_delta']>=0 and r['Etemp_ratio']<=1 for r in b),
            paired_PSNR_delta_range=[min(r['PSNR_delta'] for r in b),max(r['PSNR_delta'] for r in b)],
            paired_Etemp_ratio_range=[min(r['Etemp_ratio'] for r in b),max(r['Etemp_ratio'] for r in b)]))
    out=BASE/'results/analysis001';out.mkdir(exist_ok=False)
    write(out/'ranges.json',dict(at=stamp(),analyzer_sha256=digest(__file__),
        input_sha256={str((source/n).relative_to(ROOT)):digest(source/n) for n in ['runtime.json','contrasts.json']},
        descriptive_only=True,posthoc_success_gates=False,comparisons=rows))
    lines=['# 全部14类比较范围','', '仅完整表描述，不设事后通过门。每类8相关组均值、16来源/视图/seed配对；实际只有4来源。','',
        '|候选|参照|均值PSNR差范围|均值Etemp比范围|逐配对PSNR非负|时间不增|两者同时|',
        '|---|---|---|---|---:|---:|---:|']
    for r in rows:
        p,e=r['group_PSNR_delta_range'],r['group_Etemp_ratio_range']
        lines.append(f"|{r['candidate']}|{r['reference']}|{p[0]:+.6f}…{p[1]:+.6f}|{e[0]:.6f}…{e[1]:.6f}|{r['paired_PSNR_nonnegative']}/16|{r['paired_Etemp_no_larger']}/16|{r['paired_joint_nonworse']}/16|")
    (out/'ranges.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
