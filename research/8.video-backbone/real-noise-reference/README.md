# 真实相机噪声的已知紧凑视频参照准备

2026-12-02；Codex  (sqs_A100)。[先例86](../../5.prior-art-survey/docs/86-real-camera-noise-and-compact-video-reference.md)、[实际读取范围](process/source-reading001.json)。SDSD固定资料和零更新经典参照已经完整，并非等待旧任务；论文长期目标active未实现。

2026-12-02本轮最新：已完成[固定源码审阅](source-scope002.md)/[六原文件来源](../../../third_party/pocketdvdnet/SOURCE.json)及paper-v1.0权重获取（7839247B，原Git blob匹配，自有缓存）。作者commit固定46b6e9dfe17529dc8829011e756013a32ed34161，不随main/v1.1改选；保留原GPL-3.0，不安装整套依赖。

[CPU资格002](process/qualification002/qualification.json)已正常通过：643236参数、32人工中心/128实际象限forward、与作者完整序列/同帧/未来边界/重置误差全0、补边/有限性/BN状态通过。资格001曾在首次forward前因NumPy标量metadata安全读取被拒，原失败保留；[静态审计](process/checkpoint-static-audit001.json)后仅局部允许既有NumPy float64类型，仍weights_only=True/strict，不执行任意pickle。五帧中心含两未来，每中心作者tiled函数实际四网络调用，不能称零等待/单次dense。

[有限协议001](protocol001.md)/[冻结](process/experiment-source-freeze001.json)已完整执行，见[完整结论](findings001.md)/[0212](../../../docs/进展报告/0212-T-26120202-真实噪声视频参照完整比较与研究收敛.md)/[终态](process/terminal001.json)。原CPU1747603/start208853995在02:20:43正常889.660994秒结束，身份已无。旧64序列参照复用，四新臂新增64，合128序列/2048帧/64均值，768去噪中心/3072实际网络调用/512 F0帧/120参考估计双向对全部完整；四PNG实阅，16新数组1.702GB自有缓存。没有更新/安装/GPU或官方test。

真实window对self的组均值时间改善pre22.06%–34.60%、post10.65%–19.23%；post全部16配对质量/时间同时改善。但post对FB/DIS联合正均0/16，组时间误差全部更高；pre对强post联合正仅6/16、7/16，质量/阴影颜色并非普遍保护。保持全部正负配对，不宣称原创/普遍获胜或因果强post同延迟比较。组合647311参数/两未来/每中心四网络调用不免费，无部署/手机速度；总研究耗时不作FPS。

本固定参照完成、保留作以后共表基线，不扩权重版本/前后混合/曝光/窗口/seed或训练救分网格，不继续堆模型榜单。下一回到有差异的保函数多尺度信息路径准入；先与旧R63/V1/M1/L1及直接先例核具体机制/预算，普通重排/去偏/拼模块不当创新，不合格先纸面拒绝而非开训练。尚无新协议或确立方法，长期论文目标active。

F0原始展开训练R41早已核过并被当前权重继承，不重新当未试新方向；C1/所有旧STOP保持，不扩失败候选外部救分。真实噪声模型、压缩/KD和去噪前后顺序都已有先例，强参照准备不能替代原创主方法。原84值/PDF020/独立最终/7号与其它worktree保持。
