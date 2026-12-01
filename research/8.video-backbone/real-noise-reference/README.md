# 真实相机噪声的已知紧凑视频参照准备

2026-12-02；Codex  (sqs_A100)。[先例86](../../5.prior-art-survey/docs/86-real-camera-noise-and-compact-video-reference.md)、[实际读取范围](process/source-reading001.json)。SDSD固定资料和零更新经典参照已经完整，并非等待旧任务；论文长期目标active未实现。

2026-12-02本轮最新：已完成[固定源码审阅](source-scope002.md)/[六原文件来源](../../../third_party/pocketdvdnet/SOURCE.json)及paper-v1.0权重获取（7839247B，原Git blob匹配，自有缓存）。作者commit固定46b6e9dfe17529dc8829011e756013a32ed34161，不随main/v1.1改选；保留原GPL-3.0，不安装整套依赖。

[CPU资格002](process/qualification002/qualification.json)已正常通过：643236参数、32人工中心/128实际象限forward、与作者完整序列/同帧/未来边界/重置误差全0、补边/有限性/BN状态通过。资格001曾在首次forward前因NumPy标量metadata安全读取被拒，原失败保留；[静态审计](process/checkpoint-static-audit001.json)后仅局部允许既有NumPy float64类型，仍weights_only=True/strict，不执行任意pickle。五帧中心含两未来，每中心作者tiled函数实际四网络调用，不能称零等待/单次dense。

[有限协议001](protocol001.md)/[冻结](process/experiment-source-freeze001.json)已登记并启动一个CPU worker，身份见[阶段记录](process/qualification-stage001.json)，未完成、不依据中间排名下结论。四新臂为去噪前/后×真实窗口/同帧重复；四SDSD官方train来源×两个视图×两F0seed，全部零更新。旧64序列参照复用，新增64，计划768去噪中心/3072网络调用/512 F0帧。八GPU当前全忙，CPU两线程直接推进，不等待GPU或影响共享任务；没有新增依赖。完整后绘四固定图、实际阅图、全表判断与进展报告；运行时间不作部署速度，原25官方test未开。

F0原始展开训练R41早已核过并被当前权重继承，不重新当未试新方向；C1/所有旧STOP保持，不扩失败候选外部救分。真实噪声模型、压缩/KD和去噪前后顺序都已有先例，强参照准备不能替代原创主方法。原84值/PDF020/独立最终/7号与其它worktree保持。
