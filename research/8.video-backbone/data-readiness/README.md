# 新时间下的SDSD固定来源准备

更新：2026-12-02T01:52:21.381335+08:00；Codex  (sqs_A100)。最新[0211零更新迁移](../../../docs/进展报告/0211-T-26120201-SDSD零更新参照完整迁移结果.md)已完整64序列/1024逐帧/32均值，原1699545正常终态、四PNG实阅；[完整发现](baseline-findings001.md)。固定FB/DIS组均值时间改善约26%–40%/23%–37%，空间并非普遍正例，0SDSD更新/GPU；相关视图和四来源限制保持。以下“仅准备0CNN”是此前阶段，当前已执行256F0图和600部署/参考双向对。下一转[一个已知真实噪声参照准备](../real-noise-reference/README.md)，未启动新模型。


2026-12-02；Codex  (sqs_A100)。恢复自主目标后，重新核既有来源状态，承接R17/R67的官方train四对/各侧前16及作者排序位置配对；未换片或读官方test。HF连接搜索仍被服务禁用，官方两个固定header恢复正确206后才另立attempt002。[本次获取协议](acquisition002.md)、[固定准备](preparation002.md)。

获取正常完成128 PNG/349387330B（1个旧完整PNG再核后复用，127个新获取），旧残缺资产和失败保持。准备正常解码128个原1920×1080、8bit RGB PNG，固定原生ROI512×288和全FOV AREA480×270，四来源×两视图共八uint8缓存，不是八独立视频；没有GT对齐/均值校色/时间偏移。

[获取终态](process/acquisition-terminal002.json)、[准备终态](process/preparation-terminal002.json)、[八视图manifest](process/preparation002/manifest.json)、[四联系图实际审阅](report/preparation002/actual-review001.json)。所有原PNG和缓存只在zrh自有data，仓库只保留代码、来源、元数据及固定图。原scope源码和R67选择保持。

截至此准备阶段，0增强CNN/flow/训练/GPU；不能称方法外部验证成功。参考是作者ND/高ISO/重复机械路径；本地索引不确立sensor时钟，静态三时刻不足以证明丰富运动或精确配准。下一需独立登记固定已知参照的零训练迁移评价，不自动执行R17历史模型或扩大任何失败候选。原84值/PDF020/所有旧STOP/独立最终/7号与其它worktree保持，论文长期目标active未实现。
