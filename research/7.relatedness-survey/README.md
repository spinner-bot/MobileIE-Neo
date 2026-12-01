# MobileIE 相关性调研工作站

创建：2026-11-17T18:05:52+08:00；作者：Codex  (sqs_A100) <langxibielangle@qq.com>；触发：用户确认调研任务、收口口径及证据受限结项。

阶段工作汇报（完成于2026-11-21）：[HTML完整版](report/0001-阶段工作汇报-20261120.html)｜[Markdown原文](report/0001-阶段工作汇报-20261120.md)｜[验证记录](report/0001-visual-review.md)。本报告快照为11月20日，完整列出124项与13项结项、当前缺口和待办；该报告保留暂停时快照。用户于2026-11-21明确重新设定目标并恢复调研；G1-A0002已完成审查并发布v3队列，旧报告不回写。


分支 `survey/pre`；源基点 `demo/org@e3803178337f5951a0e1138587317ed816e64d01`。

当前状态：原113项及四次Gate1增补均已按只读标准审查冻结，正式目录v5共134个身份（52论文、71代码、11其他）。科学截止仍2026-11-17，实际获取含2026-12-02；[最新目录与完整资源入口](catalog/README-v5.md)、[第四次增补审查](docs/0011-Gate1四次增补审查-261202.md)。

G1-A0003已通过并冻结1830份证据；R3/R4连续两轮零新增，七项已按原规则评分并追加MIE-0126…0132。新v4指针已激活，hold解除；旧ID/评分/31关闭/32已开始前缀保留。Spectrum与AeroLLE截止后关联版本留collection/post-cutoff作未来更新线索，不回填旧科学截止。

G1-A0004通过后冻结100个证据文件，追加官方评分载体MIE-0133（80/A，有效序36）与专利背景陈述MIE-0134（40/B，序88）。31回执长度/SHA核验与27任务终态已审计；专利PDF/附图、法律状态和代码公开可见史限制保留。v5完整验证后激活，旧132 ID/评分与32开始前缀不变。

当前分析进度：34/134项已顺序结项（23 pass_full、11 closed_limited），526主要分级claims；MIE-0003另有[正式追加复审](resources/MIE-0003/derived/reviews/0001/report/analysis.md)。[MIE-0126 WaterTool](resources/MIE-0126/derived/report/analysis.md)及[MIE-0127 AWB-Framework](resources/MIE-0127/derived/report/analysis.md)等已封存；唯一当前为有效序35的MIE-0128 imagelab，下一MIE-0133未begin。目录v5为激活时导航快照，实际开始/关闭见[顺序日志](catalog/analysis-log.jsonl)。

这些Gate2结项属于公开文献与适用核心静态分析，不是数值复现。总体报告与Gate3预实验尚未完成，本阶段不执行Gate3。

任务：为 MobileIE 照片→视频和 ICCV 2027 科研提供全面、可追溯的相关性证据。现有5号调研仅为历史线索，不继承其 Gate 通过状态或“没有相关工作”的结论。

- [任务边界](docs/0001-任务与决策-26111718.md)
- [Gate1标准](gates/gate1-v1.md)：冻结后才启动本轮外部收集。
- [Gate2标准](gates/gate2-v1.md)：冻结后逐项执行；当前项未结项不进入下一项。
- [进展与决策](docs/0002-T-26111718-推进记录.md)
- [永久资源索引与阅读优先级](catalog/README-v5.md)
- 已结项：[MobileIE原论文](resources/MIE-0001/derived/report/analysis.md)、[官方实现](resources/MIE-0002/derived/report/analysis.md)、[AnyMod-LLVE原v1分析](resources/MIE-0003/derived/report/analysis.md)、[正式版复审](resources/MIE-0003/derived/reviews/0001/report/analysis.md)、[AMNet官方项目](resources/MIE-0004/derived/report/analysis.md)、[Ascend NPU接续](resources/MIE-0005/derived/report/analysis.md)、[Rust工程](resources/MIE-0006/derived/report/analysis.md)、[Android编码变体](resources/MIE-0007/derived/report/analysis.md)、[Android BYOM相机工程](resources/MIE-0008/derived/report/analysis.md)、[reef-track视频应用](resources/MIE-0009/derived/report/analysis.md)、[实时水下增强论文](resources/MIE-0010/derived/report/analysis.md)、[作者MRDConv发布模块](resources/MIE-0011/derived/report/analysis.md)、[FGDPA频率引导论文](resources/MIE-0012/derived/report/analysis.md)、[FGDPA作者实现](resources/MIE-0013/derived/report/analysis.md)。缺口保留在各项，不把Gate通过当论文／设备结果验证成功。
- `collection/`：来源覆盖矩阵、检索原始回执、去重／排除／追踪台账与 Gate1 审查。
- `resources/`：Gate1后分配静态ID；每项含原始资源入口、衍生过程、结论及独立Gate2记录。
- `report/`：全部资源结项后生成综合Markdown与HTML报告。
- `scripts/`：可复核的获取、核验、建表工具。只读收集，不执行外部研究代码。

原始大资料按现有规范归档在zrh自有 `data/MobileIE-Neo/cache/relatedness-survey/`，仓库保存可解析入口、源URL、时间、摘要与获取结果；检索回执、元数据、过程、结论及轻量证据入Git。不得提交凭据，不修改既有specs。不在本阶段训练或执行Gate3。

[第二阶段全量工作汇报（2026-12-02快照）](report/0002-阶段工作汇报-20261202.html)；[Markdown](report/0002-阶段工作汇报-20261202.md)、[数据快照](report/0002-stage-snapshot.json)、[实际视觉审阅](report/0002-visual-review.md)。这是过程快照；后续状态以增补status和顺序日志为准。

Gate1增补当前均已解除推进限制：[G1-A0004终态](collection/gate1-addenda/0004/status.json)。此前132目录/31结项/当前29 hold为历史阶段，保留在推进记录，不作为现时状态。
