# SDSD固定128成员获取：执行002

2026-12-02；Codex  (sqs_A100)。官方源距旧失败约19天后，两域首计划成员header均正确206/精确范围/ZIP magic，[本次证据](process/source-recheck001.json)。这只支持一次新的有界获取，不保证整个归档或所有卷可用。沿用[R67原协议](../../4.temporal-consistency/docs/exploration-r67-sdsd-fixed-acquisition-protocol.md)和原128成员selection、官方train首尾四对及排序位置对应，不换来源/帧/视图；全部官方test继续不读。

不改旧冻结代码或attempt001。复用原fetch_one/ZIP span/CRC核验函数，新执行器只改输出位置、复用规则和失败调度：最多4个在途成员、每Range≤1MiB、仅原网络5xx/timeout等最多3次技术尝试；非206/HTML/配额/权限立即保留失败并停止提交后续成员，不换端点/凭证。已在途的有限成员可正常收尾，无新域绕过。旧代码的网络超时是单请求设置，不是科研算法墙钟截断。

attempt001唯一完整PNG仅在原receipt对应selection身份、原大小/CRC32/本地SHA再次匹配时复用，记录原路径/来源，不重复下载或移动它；不复用残缺zipdata.part。其余新成员进入zrh自有data的`.cache/datasets/SDSD/pilot-r67/attempt002`，当前执行记录另在本目录process/acquisition002，绝不覆写旧记录。

完整性要求仍128成员及全部原PNG字节数、各成员解压CRC/长度/本地SHA；官方未提供整包SHA、无ETag时如实声明。失败既保存主driver收集的前缀，也扫描已结束worker receipts，避免漏报旧R67那样的晚完成单PNG。数据本体只在自有data。

本阶段不打开图像解码、生成训练/指标或执行R17历史模型。只有128完整成功后，再按原R67阶段3登记并执行固定两视图准备和图审；准备完成也不等于低照自然夜间、物理运动真值或模型外部有效性。0新CNN/flow/训练/GPU，不改C1及所有旧STOP、原主论文/最终/7号与其它worktree。源/协议/日志/manifest/报告分别密集提交并阶段推送。
