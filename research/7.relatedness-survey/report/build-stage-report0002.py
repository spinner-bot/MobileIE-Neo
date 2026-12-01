"""Create an explicitly dated progress snapshot, without scientific synthesis."""
import collections, datetime, html, json, subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

B=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
STEM='0002-阶段工作汇报-20261202'
assert not (OUT/(STEM+'.md')).exists(), 'Historical reports are immutable snapshots'
now=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
index=json.loads((B/'catalog/index-v3.json').read_text())
byid={r['resource_id']:r for r in index}
events=[json.loads(s) for s in (B/'catalog/analysis-log.jsonl').read_text().splitlines() if s]
closed=[r['resource_id'] for r in events if r['event']=='close']
begun=[r['resource_id'] for r in events if r['event']=='begin']
assert len(closed)==31 and len(begun)==32 and begun[-1]=='MIE-0029'
rows=[]
for i,rid in enumerate(closed,1):
    gate=json.loads((B/'resources'/rid/'derived/report/gate2.json').read_text())
    claims=json.loads((B/'resources'/rid/'derived/report/claims.json').read_text())
    count=len(claims['claims']) if isinstance(claims,dict) else len(claims)
    if 'claim_count' in gate:
        assert count==gate['claim_count']
    rows.append(dict(order=i,resource_id=rid,title=byid[rid]['title'],
                     status=gate['status'],claim_count=count,
                     report='../resources/'+rid+'/derived/report/analysis.md'))
counts=collections.Counter(r['status'] for r in rows)
assert counts=={'pass_full':20,'closed_limited':11}
assert sum(r['claim_count'] for r in rows)==451
snapshot=dict(created_at=now,kind='process_progress_snapshot_not_final_scientific_synthesis',
              scientific_cutoff='2026-11-17',branch='survey/pre',
              base='demo/org@e3803178337f5951a0e1138587317ed816e64d01',
              source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              indexed_resources=125,closed=31,full_public_evidence=20,evidence_limited=11,
              principal_claims=451,temporary_additions=7,provisional_total=132,
              current='MIE-0029',advancement_held_by='G1-A0003',
              pending='AeroLLE v1/v2 date-and-relation crosscheck; v1 PDF full GET still active',
              rows=rows)
(OUT/'0002-stage-snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
label={'pass_full':'充分公开材料分析','closed_limited':'证据受限结项'}
intro=f'''# MobileIE 相关性调研：阶段工作全量汇报

快照时间：{now}。科学截止：2026-11-17。推进主体：Codex  (sqs_A100) <langxibielangle@qq.com>。

**已完成31/125项资源的Gate2结项；第三次Gate1增补仍在审查，当前MIE-0029分析暂停推进。此为过程汇报，全部资源完成后的科学综合报告尚未交付。**

## 任务、分支与工作边界

目标是为MobileIE由照片扩展到视频、降低逐帧处理的视觉闪烁风险以及ICCV 2027研究提供可审查参考。当前只做文献与项目调研，不把文献作者结果当独立实验，不执行Gate3。

载体survey/pre从用户指定demo/org@e3803178337f5951a0e1138587317ed816e64d01建立。所有版本化写入独立research/7.relatedness-survey；主线算法、演示与既有specs不因本调研修改。大原件位于zrh自有cache，经工作站archive入口引用；获取与核验使用项目自有环境，未借用他人资产或GPU。

## Gate与目录状态

| 项目 | 本快照状态 |
|---|---|
| 原始Gate1与第一次增补 | 已通过并冻结；原113项追加11项至124；保留旧身份和旧审查 |
| 第二次增补G1-A0002 | PASTA一项纳入，追加MIE-0125，v3目录125项；Gate1已通过 |
| 第三次增补G1-A0003 | 暂定新增7项，未评分、未分配永久ID、未放行；暂定总量132不称正式目录 |
| 当前顺序 | 唯一begin为MIE-0029，有效序32；受第三次增补hold |
| Gate2终态 | 20项充分公开材料分析，11项证据受限结项；合计31项、451条主要分级主张 |
| 原目录未结项 | 94项，包含当前29；七项临时候选另计 |
| 追加复审 | MIE-0003正式版复审完成，单列保留，不重复计算资源数 |
| Gate3 | 仅后续任务交接；本阶段未做预实验 |

Gate标准在首次相应工作前已冻结，审查期间只读。受限结项依据用户接受口径记录获取尝试、可支持结论与未知，不称缺失正文已精读。Gate通过表示规定证据工作完成，不表示作者性能、设备结果或复现成功。

## 收集覆盖、当前增补与原件

已覆盖Semantic Scholar、OpenAlex、Crossref、官方论文/作者项目、作者与机构线索及中英文网页/中文学术站点限定查询。Crossref计数不作完整引用列表；Scholar、知网、万方、出版方限制如实保留。检索范围是MobileIE直接被引与具体关联，不无限扩展整个轻量视觉或视频增强领域。

第三次增补的七个临时身份是：TeamPAK专门去噪论文；NN-Dataset中的LiteDenoiseNet实现与训练统计；ChunxiaoLe/AWB-Framework；zebka/llie-bench-app；zeroswo/imagelab中具体MobileIE载体；jonwenjen/WaterTool；Layla Al Homoud的MobileIE/UIEB研究活动公开声明。活动声明未证明结果；同名MobileIE-6Ch项目的不同参数口径也未在收集阶段强行合并。

NN-Dataset取得589146文件完整Git树及614个相关原件，GitHub截断树单独披露。四个新增项目源档分别按24/54/700/133文件完成Git blob及ZIP CRC核验。Android两次公开release的八APK及两checksum文件全部取得并校验；未安装APK、加载模型或认证签名。

第3轮补漏完成零新增/零待办：OpenAlex46条中45条绑定旧身份，Spectrum首次公开于11月21日，单列快照外更新线索。Python/JavaScript初始检索受1000上限与动态索引影响，后用互斥大小桶补足；共1555固定文件，305独立内容原件完成符号上下文核验。100条网页命中全部处置。此为限定来源与范围的收口证据，不是全网无遗漏证明。

第4轮取得S2 DOI路线40条（初429失败不作空结果，正常冷却后成功），另核Crossref主锚、C++/Rust/Kotlin七文件和37网页命中。AeroLLE在11月24日v2明确引用MobileIE；8月v1 HTML标题不同，38条参考中未检出目标身份。完整v1 PDF仍在正常GET以交叉核验，未因此签零新增或放行Gate1。

最新原件审计覆盖1015份终态回执、491791323字节保存证据，0长度/摘要错误；该量含失败体、不完整体与重复副本，非独立原件总量。1006 success、6 HTTP error、1用户暂停、1大小上限、1Range版本检查失败分别留存。活跃完整GET不在该终态快照中。31项旧关闭、追加复审、只读Gate与v3冻结实际验证无变化。

## 已结项资源：逐项入口

以下是工作完成度，不是跨资源科研结论。每项原件manifest、阅读记录、主张锚、分析报告、Gate2与完整性审计保存在对应资源目录。

| 有效序 | 静态ID与资源 | 结项类型 | 主张数 |
|---:|---|---|---:|
'''
md= intro+''.join(f"| {r['order']} | [{r['resource_id']} · {r['title'].replace('|',' / ')}]({r['report']}) | {label[r['status']]} | {r['claim_count']} |\n" for r in rows)
md+='''
## 版本管理、可审查性与剩余工作

按原件获取、范围处置、阅读、主张、审查、关闭和下一项begin分模块密集提交；关闭与下一项开始分开提交。使用fetch、必要时merge --no-ff和普通push，禁止pull/FF/rebase/squash/强推。最近已确认推送67e0f31be；本报告构建时提交记录见snapshot.json，报告自身将单独提交并阶段推送。

下一步是完成AeroLLE旧版交叉核与第4轮审查，只有符合两轮连续零新增、无未处理线索及原件审计条件后才冻结第三次增补；其后按原价值规则追加静态ID、保留已开始前缀并重排未开始队列，恢复MIE-0029，逐项Gate2结项。所有资源完成后才统一分析其结论，制作最终中文Markdown与具视觉设计的HTML科学总报告。预实验候选和缺口留给另行发布的实验分支任务。

可审查入口：[任务与决策](../docs/0001-任务与决策-26111718.md)、[完整推进记录](../docs/0002-T-26111718-推进记录.md)、[Gate1](../gates/gate1-v1.md)、[Gate2](../gates/gate2-v1.md)、[目录v3](../catalog/README-v3.md)、[顺序日志](../catalog/analysis-log.jsonl)、[第三次增补状态](../collection/gate1-addenda/0003/status.json)、[原件审计快照](../collection/gate1-addenda/0003/source-integrity-review012.json)、[快照外Spectrum线索](../collection/post-cutoff/20261202-spectrum/README.md)。旧阶段汇报保留历史数字，不回写为当前状态。
'''
(OUT/(STEM+'.md')).write_text(md)

# Render a small dependency-free Markdown subset used above. No external assets.
def inline(s):
    import re
    s=html.escape(s)
    s=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',s)
    return re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',s)
parts=[];table=False
for line in md.splitlines():
    if line.startswith('|'):
        cells=[c.strip() for c in line.strip('|').split('|')]
        if all(set(c)<=set(' :-') for c in cells):continue
        if not table:parts.append('<div class="table-wrap"><table>');table=True
        parts.append('<tr>'+''.join('<td>'+inline(c)+'</td>' for c in cells)+'</tr>');continue
    if table:parts.append('</table></div>');table=False
    if not line:continue
    if line.startswith('# '):continue
    if line.startswith('## '):parts.append('<h2>'+inline(line[3:])+'</h2>')
    else:parts.append('<p>'+inline(line)+'</p>')
if table:parts.append('</table></div>')
css='''
:root{--ink:#152a38;--muted:#536a77;--line:#dce4e6;--paper:#fbfcfa;--teal:#096b67;--amber:#9c5914}
*{box-sizing:border-box}body{margin:0;background:#edf1ef;color:var(--ink);font:16px/1.85 system-ui,-apple-system,"Noto Sans CJK SC",sans-serif}
main{max-width:1120px;margin:40px auto;background:var(--paper);border:1px solid var(--line);padding:48px 56px}
header{border-bottom:2px solid var(--ink);padding-bottom:28px}small,.eyebrow{color:var(--muted);letter-spacing:.1em}.eyebrow{font-size:12px;text-transform:uppercase}
h1{font-size:clamp(28px,4vw,46px);line-height:1.3;margin:14px 0}h2{font-size:23px;border-top:1px solid var(--line);margin-top:38px;padding-top:25px}
p{margin:16px 0;overflow-wrap:anywhere}a{color:var(--teal);text-underline-offset:3px;overflow-wrap:anywhere}a:hover{color:#163f76}strong{font-weight:650}
.badge{display:inline-block;border:1px solid #d2b18e;background:#fff6e8;color:var(--amber);padding:4px 12px;border-radius:3px;font-size:14px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:26px 0}.stat{border:1px solid var(--line);padding:16px;background:#fff}.stat b{display:block;font-size:34px;line-height:1.4}.stat span{color:var(--muted);font-size:13px}
.bar{height:13px;background:#e1e8e5;overflow:hidden;border-radius:2px;margin-top:14px}.bar i{display:block;width:24.8%;height:100%;background:var(--teal)}
.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:16px 0}td{padding:12px 10px;border-bottom:1px solid var(--line);vertical-align:top}tr:first-child{font-weight:650;background:#e9efec}td:first-child{white-space:nowrap}tr:hover{background:#f1f6f3}
footer{border-top:2px solid var(--ink);margin-top:36px;padding-top:14px;color:var(--muted);font-size:13px}
@media(max-width:760px){main{padding:24px;margin:0;border:0}.stats{grid-template-columns:repeat(2,1fr)}.stat b{font-size:27px;white-space:nowrap}h2{font-size:21px}td{padding:9px 7px}table{min-width:700px}.table-wrap::before{content:"表格可左右滑动";display:block;font-size:12px;color:var(--muted)}}
@media print{body{background:#fff}main{margin:0;padding:0;max-width:none;border:0}a{color:inherit}.table-wrap{overflow:visible}tr{break-inside:avoid}h2{break-after:avoid}.stats{grid-template-columns:repeat(4,1fr)}}
'''
document='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MobileIE 相关性调研 · 阶段工作全量汇报</title><style>'+css+'</style></head><body><main><header><div class="eyebrow">MobileIE-Neo / Research workstation 07 / Progress snapshot 02</div><h1>相关性调研<br>阶段工作全量汇报</h1><span class="badge">Gate1第三次增补审查中 · 非最终科学综合</span><div class="stats"><div class="stat"><b>31 / 125</b><span>正式目录已结项</span></div><div class="stat"><b>20 + 11</b><span>充分公开分析 + 受限结项</span></div><div class="stat"><b>451</b><span>有锚主要分级主张</span></div><div class="stat"><b>7</b><span>待增补冻结的临时身份</span></div></div><small>正式目录结项24.8%；新增候选尚未计入分母</small><div class="bar" aria-label="正式目录结项31项，共125项"><i></i></div></header>'+''.join(parts)+'<footer>独立工作站 · survey/pre · 2026-12-02快照。与同期Markdown和0002-stage-snapshot.json共同留档。无外部脚本、字体、分析服务或网络依赖。</footer></main></body></html>'
(OUT/(STEM+'.html')).write_text(document)
print(json.dumps(dict(closed=len(rows),claims=451,md_bytes=len(md.encode()),html_bytes=len(document.encode()))))
