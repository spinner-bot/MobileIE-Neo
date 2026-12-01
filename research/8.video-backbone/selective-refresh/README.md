# C1：局部非线性骨干的选择性刷新

2026-12-02；Codex  (sqs_A100)。用户明确恢复自主目标后，按[直接先例85](../../5.prior-art-survey/docs/85-selective-refresh-and-noise-truncation-boundaries.md)和[事前协议](protocol.md)完成一次CPU筛查，没有新训练/GPU。

完整保留原F0，prefix=head+body局部带halo实际重算，GAP/attention/tail每帧更新；固定32瓦片/25%预算，与循环调度和同mask RGB缓存比较。人工边界/分段/首帧/reset/因果资格通过；八训练抽样窗×两F0种子完整96序列/768逐帧/24均值/20比较，实际四SYN/三ND源，非独立DEV。

[完整决定](decision.md)：2/20，仅SYN对较差循环调度通过；相对F0均值质量低5.18–7.58dB、Etemp高至2.53–3.64倍。实际patch Conv比.4715–.4961但非速度，质量资格失败，因此不扩完整成本/训练/DEV/JOD/手机。停止该固定预算/瓦片/描述/缓存位置/无对齐及补救网格；不能据此否定全部稀疏网络。已有DeltaCNN等噪声截断/稳定性先例，不主张原创。

[完整表](results/probe001/tables.md)、[四图与80配对](report/analysis001/)、[实际图审](report/analysis001/actual-review001.json)、[终态/资产范围](process/terminal001.json)、[过程](process/journal.md)。大数组仍仅在zrh自有data；源冻结保持，不按旧PID重启。长期论文目标active未实现，全部旧STOP/原84值/PDF020/独立最终/7号及其它worktree保持。
