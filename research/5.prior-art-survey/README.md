# 5. 前期调研与重复性风险（Prior-Art Survey）

最新2026-12-02：[90 TAMI配对记忆与发布边界](docs/90-paired-memory-adaptation-and-release-boundaries.md)固定eb78f7dd3fa2，只读README和三个指定源码，未取权重/示例像素/全文。配对记忆和照明注入已有直接先例，不开普通memory训练；未发布配置不填复现成绩。另补强F0固定量化数值资格，完整0/12见[0216](../../docs/进展报告/0216-T-26120205-TAMI先例核查与强基线部署精度资格.md)，标准量化不当创新，手机/方法仍缺。

最新2026-12-02：[89 条件干净特征与不确定性主张](docs/89-clean-feature-marginals-and-uncertainty-claims.md)核PUIE-Net摘要/引言/方法起始和U2CLLIE摘要，阅读范围有限；概率增强、NLL与平方矩公式已有先例。对应CF1在四可学性门后完成有限任务56门0过，见[0215](../../docs/进展报告/0215-T-26120204-条件干净特征有限训练与完整止损.md)；不凭预训或zero-v退化主张原创/完整后验，固定配置STOP。

2026-11-21T15:45:42.346792+08:00；Codex  (sqs_A100)。note84的[I1-S正式接续/0207](../../docs/进展报告/0207-T-26112115-八帧稳定化基线资格与双种子正式学习.md)已使用作者Simple learned源/配置，通过CPU/CUDA资格后在冻结F0上训练完整层与仅输出两个标准层级，真正T8/各80K×两seed。仍是已发表基线适配，不把EMA/更多训练当新颖性，当前无DEV质量结论；原作者23选定源保持、controlled高费用决定和全部旧STOP不改。

2026-11-21T15:09:20.799735+08:00；Codex  (sqs_A100)。[note84：Instant Video Models](docs/84-instant-video-models-and-controlled-spatial-reference.md)补NeurIPS2025直接先例，核v1§3–5/D/E选择段和固定作者controlled/空间核/UnifiedLoss源码；普通冻结适配、因果EMA/空间核非创新。[I1/0206](../../docs/进展报告/0206-T-261121-已发表稳定化基线接入与分辨率费用评估.md)只完成MobileIE任务接入资格及原生分辨率费用分析，不是原HDRNet成绩复现或新方法。原代码/许可保持；下一已发表Simple learned基线待登记，全部旧STOP与最终封存保持。

2026-11-21T14:49:32.684696+08:00；Codex  (sqs_A100)。[note83：固定时滞与运动状态](docs/83-fixed-lag-smoothing-and-motion-state-boundaries.md)实际核作者教材§8.2/例8.1/§10.5抽取文字和1998论文索引摘要，未声称取得1965/1998全文。RTS/固定时滞/运动补偿非新原理，光流采样不等于校准协方差增益。对应[F1/0205](../../docs/进展报告/0205-T-261121-固定未来创新平滑完整结果与止损.md)已完整6/16失败：同未来直接混合的全部20条件时间更优，经典参照与局部正例保存、固定函数补救网格STOP。不是确立方法或重新开放旧候选，论文目标active。

最新2026-11-17：[70 增量执行与保持函数度量的边界](docs/70-incremental-inference-and-functional-gauge-boundaries.md)实际核DeltaCNN差分/非线性/截断累计、Sigma-Delta特定当前rounding等价、MotionDeltaCNN贡献/图注和DFQ通道尺度公式，不执行外部代码/采用其速度；MR-VNet仅索引/PDF检索片段未作架构证据。[R87/0167](../../docs/进展报告/0167-T-26111714-平方表征保持函数校准与匹配前提止损.md)原CPU32秒正常，RGB数值保持但四组匹配前提0/4，停止全局度量网格，非新方法。下一[更早stem信息问题](../4.temporal-consistency/docs/next-core-question-after-r87.md)仍待共享/几何描述/正交分支直接先例核查与完整因果设计，不能把普通共享或正交约束当创新。paper020/旧STOP/保留最终保持。

最新实验接续：[R86/0166](../../docs/进展报告/0166-T-26111711-固定快速DIS经典参考完整质量与配对成本.md)已完成note69所提唯一固定native DIS ULTRAFAST传统对照；并非新论文/新方法或改先例读过范围。域平均PSNR/JOD正、CPU快约16%–26%，但逐源JOD/ND时间失败，联合0/4，保留trade-off、不扩preset/尺度/阈值或传统家族。原note69“0图像calc”描述的是执行前getter核查，当前完整实验证据以R86为准；来源/脚本/全部结果与20图实际审阅已分开提交。创新/自然动态/手机/独立最终仍缺，paper020/旧STOP保持。

最新2026-11-17：[68 联合流-特征学习先例及成本优先级](docs/68-joint-feature-motion-learning-and-cost-priority.md)、[69 快速经典DIS缺口](docs/69-fast-classical-flow-reference-gap.md)。JFFRA方法节选实际核查，IFRNet仅官方检索线索/HTML404与PDF403后停止；UbiEnlight仅摘要回访，不虚称新全文阅读。DIS仅原作者摘要/正式OpenCV4.11 API和现库ULTRAFAST getter，尚未输入图像或调用calc，不移入文献速度。R85现有half-FB完整CPU计时正常、1.79–1.91倍raw，仅限本参考而非所有flow/手机；[0165](../../docs/进展报告/0165-T-26111711-现有强基线完整CPU流水线成本与快速传统参考缺口.md)。下一固定快速经典对照待另立协议，不以普通共享/softmax/蒸馏/已知DIS宣称创新或解封旧STOP；paper020/保留最终/论文缺口保持。

最新[note67：蒸馏目标与状态支持](docs/67-distillation-targets-and-state-operator-support.md)：2020差分KD与Sobolev/Jacobian随机导数匹配均有先例，普通KD不作为新点；R28源码实际GT监督/teacher仅对应，R80旧误称已独立勘误、不改原冻结协议。[0163](../../docs/进展报告/0163-T-26111710-状态算子范围检验与监督来源勘误.md)固定CPU前置H1/H2均过，支持下一不同核心设计，不是性能/原创证明；无外部代码执行/新权重数据，已记录两403原入口停止与实际阅读范围。旧STOP/保留最终/paper020和论文目标保持。

此前实验边界：[0162/R82](../../docs/进展报告/0162-T-26111708-自参照修正完整联合结果与局部路线止损.md)原48K/全CPU与JOD/20实际图审完整结束，A/B各8/24而两资格False，按原线停止本H局部网格。对raw约7%–13%时序收益保留，但对强rec仍高约30%–42%，不凭恒等/注册参数/诊断主张创新。note66核混合/残差先例与解释边界保持，下一新假设先核与旧STOP/先例差异；paper020/最终像素/论文缺口保持，目标active。

最新[note66：核混合与保留当前函数的训练](docs/66-kernel-mixtures-and-reference-preserving-learning.md)：KPN允许有符号核，BPN已有正归一化共享基/逐像素混合；基本核混合不作为新贡献。F2R正文与固定作者代码仅阅读不执行，实际残差路径依赖当前粗基线/flow，不能套用纯历史加性独立方差结论。[0159](../../docs/进展报告/0159-T-26111706-核预测先例收口与自参照修正原型资格.md)仅CPU资格通过，非正式训练/有效方法；实际阅读范围见source-reading。


目标：在动模型之前，把 MobileIE 的引用图、同组接续工作、TeleAI/工业界线索、以及视频时序一致性方向梳理完整，回答三个问题：

此前实验边界：[0157](../../docs/进展报告/0157-T-26111703-有限前缀条件读出完整负结果与先例边界.md)/R80完整24比较4通过、tail0/12、20固定图实际审阅已收口，无活跃原任务；note65实际核小通道参数与图像/视频线性展开先例。前缀系数低成本设定未取得强rec收益，停止本局部网格，不把无GT/ridge或负结果当独立创新；paper020/旧STOP/最终像素及论文缺口保持。

最新补充：[65 GainTuning与图像/视频SURE-LET直接先例](docs/65-gain-tuning-and-linear-expansion-priors.md)，三个主源PDF六页公式已实际查看，确认小通道适配、非线性基线性组合和视频系数求解都有先例；R80当前门控条件读出/有限前缀只是具体可检验设定，不自动成为创新。NL-Ridge只读摘要，不声称全文/实现或成绩复现；原R80感知继续、31源和24门槛不改。

最新2026-11-17：[64 有限前缀参数状态](docs/64-parameter-state-and-finite-prefix-readout.md)先回读旧输入滤波/聚合训练，避免重复；定向读MF2F在线权重/噪声图、CoLIE图像特定优化及AdaEnlight配置适配，基本在线拟合和小系数状态不自动构成创新。未执行外部代码/取权重视频或声称完整复现；一次MF2F CVF PDF403停止，公开arXiv正文阅读范围独立记录。见[0156](../../docs/进展报告/0156-T-26111702-有限前缀条件读出资格与完整CPU评价.md)：R80固定训练窗资格通过、两原CPU完整结束，感知/24联合门槛/实际图审仍待，尚无方法收益结论。旧STOP/最终像素/paper020与论文缺口保持。

最新2026-11-17：[63 FIP正文诊断与课程新颖性边界](docs/63-fip-diagnostics-and-curriculum-novelty-boundary.md)定向读公开HTML训练/诊断章节，确认等预算课程、当前替代SFD/梯度PCIF均有先例；未核完整PDF图表/成绩，LVD仅出版摘要与旧固定代码，一次普通PDF403后停止。两README只存自有cache，无新数据/网络/训练。见[0155](../../docs/进展报告/0155-T-26111702-课程完整负结果与训练诊断先例收口.md)：R79完整16比较0/16，停止本课程局部网格；不由迁移课程/暗域正确性/因果输入或已有诊断主张原创，原论文有效性不被本pilot否定。paper020与方法/自然动态/手机/最终缺口保持。

前序[62 训练信息课程与低光光度迁移](docs/62-training-information-curricula-and-photometric-transfer.md)固定作者FIP/LVD代码，核遮帧/插帧及不平衡噪声的直接先例、未来信息和flow边界；R78人工光度资格92/92，亮GT残差缩放无噪也改曝光。0真实视频/模型/SGD/GPU，非新方法或课程有效性证据。见[0152](../../docs/进展报告/0152-T-26111620-训练信息课程先例与低光光度资格.md)；R75/R76已完整结束、R77停止，以下活跃/等待提示均为历史。

2026-11-13定向增量：[57 公开因果RGB参考代码资格](docs/57-causal-reference-code-feasibility.md)，区分EVRNet第三方超分移植与ReBotNet作者发布架构，保留固定token/初始化/训练预算及CPU功能结果边界；不是新方法、画质表或完整原文复现。

同日后续：[58 DID/R-DID连续性与获取边界](docs/58-did-rdid-continuity-and-acquisition-boundaries.md)，区分逐帧合成与连续配准视频；作者入口403后停止，资料未取得，不增加已完成基准数。R75正式活跃与R76补充等待以[0117报告](../../docs/进展报告/0117-T-26111321-自条件补充评价链冻结与实际等待接续.md)和真实runtime为准。

[59 发布代码时间信息路径](docs/59-rebotnet-token-path-and-control-interpretation.md)核实六通道stem与独立token分支均读历史；token池化对为同帧相邻块，后续全局MLP可跨两槽混合。人工索引原语检查0训练/真实模型读出/视频/CUDA，只限制消融解释，不当bug、实际失败原因或新增方法。

[60 SMOID公开demo接口](docs/60-smoid-public-demo-reference-and-temporal-scope.md)固定作者53e81c4、六源blob核验：demo清单input/GT同路径，packed RAW/整片段HE/32帧窗口不直接等价因果RGB配对参考。Cam1一次匿名HEAD404后停止、0body/像素，不循环同入口，不推断完整数据无GT或另两包失效。仍未增加外部配对基准；原任务同身份活跃/双seed8300及阶段过程见[0118](../../docs/进展报告/0118-T-26111321-SMOID公开样例参考身份与获取边界.md)。

[61 原模型效率引用纠正](docs/61-mobileie-efficiency-attribution-correction.md)修正早期research2“手机1100FPS”及4047/4075混用；v1表1 GPU .895ms/SoC6.72ms分开、当前代码4075注册/FSTS28。0forward/已训练权重/视频/GPU，原Windows速度和两嵌图保持；当前paper018的4075/手机ms缺失不改。双seed8700、四原PID活跃及完整边界见[0120](../../docs/进展报告/0120-T-26111322-原模型效率引用与注册参数口径纠正.md)。

1. 是否已经有人解决 MobileIE 的视频闪烁？（避免重复）
2. 导师提到的“电信接续研究”具体是什么？能否证实？
3. 我们的选题还剩下什么可发表的空间？哪些表述会被审稿人指为重复？

- 状态：**首轮完成，持续随实验增量核查**（最近2026-11-11）；计数快照仍标原日期，方法边界随新证据更新
- 关联：[4 号工作](../4.temporal-consistency/README.md)、[3 号基线](../3.video-flicker/README.md)、[2 号复现](../2.reproduction/README.md)
- 进展报告：[0008-T-261105-前期调研与重复性风险](../../docs/进展报告/0008-T-261105-前期调研与重复性风险.md)

## 1. 首轮核心结论（2026-11-05历史快照）

1. **未发现“MobileIE + 视频时序一致性/闪烁”的直接工作。** S2 抓到 33 篇引用、OpenAlex 18 篇、Crossref 15 次被引；逐条扫描标题与摘要，唯一明确的视频 LLVE 引用是 *AnyMod-LLVE*（ICML 2026，多模态重模型），不涉及极轻量单图网络扩展。
2. **同组接续工作有 5 篇，但全部是图像任务**：YUV 轻量低光（同第一作者）、LiteIE、IGDNet、频域双路径水下增强、DRNet 动态重参数化。它们是最近的“重复性风险源”，但没有一篇做视频/时序。
3. **TeleAI/中国电信线索未能证实。** 公开引用索引中没有 TeleAI 署名的 MobileIE 引用；TeleAI 2026 中文综述《极端环境图像退化、处理与应用研究综述》的 85 条公开参考文献中也没有 MobileIE。可能存在未被 Crossref/OpenAlex/S2 收录的中文期刊或内部工作，需要导师给出确切出处后复核。
4. **后处理是必须比较的强基线。** 首轮“降73%”来自旧实现；后续修复边界、warp方向与缓存问题后，当前结论应以4号工作报告0015及其前置报告为准。
5. 当时建议的差异化（尚未确认方法）：**JND/可见性加权的训练期时序一致性 + 重参数化兼容 + 4K 参数/手机实时**，并用逐模块消融解释“闪烁来自哪里”，避免被评价为“把已有 temporal loss 套到 MobileIE 上”。

## 2. 产出

| 产出 | 位置 | 内容 |
| --- | --- | --- |
| 检索方法与可复现性 | [`docs/01-search-method.md`](docs/01-search-method.md) | API、查询词、日期、计数口径、局限 |
| MobileIE 引用全表 | [`docs/02-mobileie-citations.md`](docs/02-mobileie-citations.md) | 33 条引用、分类、相关性 |
| 同组接续工作 | [`docs/03-direct-followups.md`](docs/03-direct-followups.md) | 5 篇同组工作 + 3 个竞赛报告的细节 |
| TeleAI/工业界核查 | [`docs/04-teleai-and-industry.md`](docs/04-teleai-and-industry.md) | 线索、证据、候选、验证方案 |
| 视频时序方法综述 | [`docs/05-video-temporal-survey.md`](docs/05-video-temporal-survey.md) | 对齐/循环/注意力/后处理/多模态/RAW 六类 |
| 轻量部署综述 | [`docs/06-lightweight-deployment.md`](docs/06-lightweight-deployment.md) | 重参数化、量化、蒸馏、延迟/能耗指标 |
| 新颖性与重复风险 | [`docs/07-novelty-and-overlap-risk.md`](docs/07-novelty-and-overlap-risk.md) | 空白、候选贡献、审稿人质疑与实验对策 |
| 后续受控探索相关工作 | [08](docs/08-exploration-literature-map.md)、[09](docs/09-feature-products-and-temporal-correlation.md)、[10](docs/10-streaming-denoising-and-equal-information-controls.md) | 训练、双线性/移位、流式去噪及等信息对照 |
| 数据与可靠性 | [11](docs/11-real-video-data-readiness.md)、[12](docs/12-motion-validity-and-quality-constrained-history.md) | ND实拍数据边界、运动有效性、质量约束 |
| 因果训练与多项式噪声 | [13](docs/13-training-objectives-and-causal-state.md)、[14](docs/14-polynomial-noise-and-bias-variance.md) | 近期训练先例、二次映射假设、偏差方差分析及未完成精读 |
| 状态及优化控制 | [15](docs/15-temporal-shift-baseline-scope.md)、[16](docs/16-optimization-and-reparameterization-controls.md) | 原TSM范围、可折叠分支与训练等价边界 |
| 已发表去噪复现入口 | [17](docs/17-published-denoiser-reproduction-readiness.md) | 官方权重/推理接入、未来等待与未完成LLVE对照 |
| 递归、函数保持与来源接口 | [27](docs/27-recursive-fusion-baseline-boundaries.md)、[28](docs/28-preserving-spatial-function-and-state-stability.md)、[29](docs/29-raw-srgb-benchmark-boundaries.md) | 传统强参考、状态稳定性先例、RAW/sRGB和同名数据来源核验；均不独占创新 |
| 汇报材料 | [`report/prior-art-survey.html`](report/prior-art-survey.html) | 单文件 HTML，资源内嵌，可离线打开 |
| 原始数据 | [`data/`](data) | S2/OpenAlex 原始 JSON、Crossref 元数据、规范化 CSV |
| 抓取脚本 | [`scripts/fetch_citations.py`](scripts/fetch_citations.py) | 可重跑的引用抓取（带退避） |
| 规范化脚本 | [`scripts/normalize_citations.py`](scripts/normalize_citations.py) | 分类与 CSV 生成 |

## 3. 复现

```bash
PY=F:/dev-tools/python-envs/MobileIE-Neo/Scripts/python.exe

# 抓取（S2/OpenAlex 有速率限制，脚本会退避重试）
"$PY" research/5.prior-art-survey/scripts/fetch_citations.py

# 规范化
"$PY" research/5.prior-art-survey/scripts/normalize_citations.py
```

- [18 数据域与公开增强模型准备度](docs/18-data-domain-and-published-enhancement-readiness.md)：SDSD正文ND/ISO边界、StableLLVE真实推理、FastLLVE多尺度/时间/LUT先例。

- [19 配对证据与真实调光数据](docs/19-registration-evidence-and-real-lighting-data.md)：BVI版本/登录获取边界，R18实际OLiVES反证，避免用文献批评替代本项目测量。

## 4. 计数口径

| 来源 | 计数 | 说明 |
| --- | --- | --- |
| Semantic Scholar | 33 | 含 arXiv 预印本，作者/摘要最全 |
| OpenAlex | 18 | 以正式发表为主，含机构信息 |
| Crossref | 15 | 以 IEEE 正式版为准 |

三者不一致是正常的索引差异；正式论文中引用“截至 2026-11-05，MobileIE 在 S2/OpenAlex 分别有 33/18 篇引用”。

## 5. 局限

- Google Scholar 未做逐条人工核查（无法直接抓取），可能有遗漏；
- 中文期刊（知网/万方）覆盖不足，TeleAI 线索可能藏在这里；
- 引用列表是快照，2026 年新论文仍在增加；
- 摘要扫描只能发现显式提到 video/temporal 的工作，隐性使用无法仅靠摘要判断。

## 6. 下一步

- [ ] 让导师提供“电信接续研究”的确切论文/作者，或授权联系作者；
- [ ] 用 Google Scholar 人工复核 33 条引用之外的遗漏；
- [ ] 精读 YUV、LiteIE、DRNet、AnyMod-LLVE 四篇，确认是否含时序成分；
- [ ] 每月更新一次 `fetch_citations.py` 的输出，作为“查重台账”；
- [ ] 把 [`docs/07-novelty-and-overlap-risk.md`](docs/07-novelty-and-overlap-risk.md) 的差异化表述写进开题/论文 Introduction。

## 7. 修订记录

- 2026-11-05 · claude code (local)：创建 5 号工作，完成首轮引用抓取、分类与重复性风险分析。

- 2026-11-11T16:51:31.316795+08:00 · Codex  (sqs_A100)：补齐08–14增量入口，明确首轮计数/建议为历史快照，并移除旧光流改善数字的当前证据地位。

修改：2026-11-11T18:39:15.432022+08:00；作者：Codex  (sqs_A100)；原因：索引15/16，避免将训练优化或简化参考误作新颖性。

修改：2026-11-11T19:15:36.577012+08:00；作者：Codex  (sqs_A100)；原因：索引已运行FastDVDnet及BSVD入口核查。

修改：2026-11-11T20:24:45.731053+08:00；作者：Codex  (sqs_A100)；原因：索引R14/R15完整结果及新的结构/数据问题。

修改：2026-11-11T21:21:00.783613+08:00；作者：Codex  (sqs_A100)；原因：索引0027几何负结果与后续时间冗余问题。

- [20 历史利用与聚合训练先例](docs/20-reference-collapse-and-aggregation-training.md)：KPN参考帧局部极小值、辅助退火及短训练日程边界；R21无新增辅助损失。

修改：2026-11-11T22:23:36.759961+08:00；作者：Codex  (sqs_A100)；原因：索引已读原文/固定源码与重复风险核查。

- [21 噪声变换与warp假设](docs/21-noise-transforms-and-resampling-assumptions.md)：Noise2VST固定源码/正文阅读，空间插值矩与时间噪声方差的边界。

修改：2026-11-11T22:40:33.143257+08:00；作者：Codex  (sqs_A100)；原因：索引原模型统计适配的相关工作与自监督限制。

- [22 监督目标与条件假设](docs/22-training-objectives-and-conditional-assumptions.md)：Noise2Noise原理论/相关噪声段落阅读，R26梯度尺度与global clip耦合边界。

修改：2026-11-11T23:56:37.412147+08:00；作者：Codex  (sqs_A100)；原因：索引训练目标的前提与优化控制。

- [23 时间双线性先例](docs/23-temporal-bilinear-prior-and-operator-controls.md)：ABM原文/初始化先例及FST算子控制边界。

修改：2026-11-12T00:53:28.926200+08:00；作者：Codex  (sqs_A100)；原因：索引已核查先例，约束后续新颖性主张。

- [24 对应校准与独立性](docs/24-alignment-calibration-and-independence.md)：STBN原文/固定代码与精确选择反例，区分有监督和blind-spot假设。

- [25 骨干计算与流式状态](docs/25-compute-allocation-and-streaming-state.md)：R28路线冻结后的NAFNet/BSVD固定源码补读、TLC已知空间控制及未训练预算；乘法/移位/零初始化不作为新颖性，状态逻辑元素不替代真实storage/峰值。

修改：2026-11-12T01:32:47.707565+08:00；作者：Codex  (sqs_A100)；原因：索引对应与统计依赖的深度核查。

- [26 跨帧训练与推理边界](docs/26-cross-frame-training-and-inference-boundaries.md)：补读VLLVE++正文中的CFIM/训练期对应精化，区分参考帧依赖与单帧路径；近期方法的读取深度和未复现项分别保留。

修改：2026-11-12T05:16:58+08:00；作者：Codex  (sqs_A100)；原因：索引训练/推理依赖和同信息比较边界。

修改：2026-11-12T08:16:59+08:00；作者：Codex  (sqs_A100)；原因：索引递归强基线、函数保持及数据接口的有界增量核查。

- 增量来源核查（2026-11-12T13:10:09.132243+08:00）：[LENVIZ图像/视频边界](docs/30-lenviz-image-and-video-scope.md)，作者交叉链接确认，未取得像素；[DarkVision版本说明](docs/29-raw-srgb-benchmark-boundaries.md)补正式2026出版信息，不以DOI年份代替文献年份。

- [TLC空间强对照与实际成本](docs/31-tlc-strong-spatial-control.md)：补读固定算法源码，区别于R24门控替换；尚未进行新质量评价。

- [时间归一化边界](docs/32-temporal-normalization-boundaries.md)：DNR正文与FLAIR未核验范围；不把BN打包当创新。
- [有理激活先例与根部候选](docs/33-rational-activation-boundaries.md)：PAU明确已有，候选仅待原型，不称新视频方法或零开销。

- 2026-11-13：[双矩历史的先例与噪声解释边界](docs/54-moment-history-equivalence-and-noise-boundaries.md)。SVGF已有重投影时间矩，MSTMN区分噪声/对齐权重；R73混合矩的条件二次展开与插值离散度分析限制创新措辞。原固定训练继续，不改活跃源码或注册门槛。

- 2026-11-13：[DarkVision获取与视频参考边界](docs/56-darkvision-access-and-temporal-baseline-scope.md)。补读v1末尾合理申请声明、TC-DVE三帧输入及专门评价处理，当前仍无确认的官方像素入口；未联系作者/下载数据/新增模型，不把未核同名HF认作官方。R74原seed1继续，未改冻结依赖或门槛。
