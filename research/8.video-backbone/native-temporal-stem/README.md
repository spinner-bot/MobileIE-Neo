# NT1：原生第一层时间支持

2026-12-02；Codex  (sqs_A100)。[先例87](../../5.prior-art-survey/docs/87-function-preserving-multirate-and-native-temporal-support.md)先拒绝纯保函数多相位重排，转一个有限、明确不同于pool4状态的输入支持问题。普通三tap时空卷积及继承图像预训均是已知技术，不预宣布原创或投稿方法。

[固定协议](protocol001.md)：原第一Conv5读取当前与两过去RGB，过去权重0/当前原核，保留原PReLU/FSTS及所有权重；plain、同帧复制self和causal独立训练，同批T8/128、GT MSE、Adam1e−5，每臂512×两F0起点，总3072更新/24576学生帧。self同参数计算但有效tap和可折叠，仅4075空间函数自由度，优化亦不同；这个限制不以“同容量”掩盖。两个F0起点共用同训练/评价数据，不是独立场景数。

[人工CPU资格](process/qualification001/qualification.json)已正常通过：初始三臂对F0误差0，扰动后self-fold1.54e−5、stream8.11e−6（预定2e−5内）、过去梯度非零、自复制无他帧梯度/未来前缀差0。三个Adam资格更新全丢弃；未把有限梯度当有效时间收益。

[35具名源冻结](process/training-source-freeze001.json)后CPU顺序链已启动，进程身份/状态见process/chain001和process/train001；未完成/不按部分loss挑模型。完整后评价16个训练场景T8窗×两个F0seed×11输出，352序列/2816帧/44均值和44必要门，包括全部三个空间底座自己的FB/DIS。任何必要门失败，就按协议停止该固定三tap/Conv5/512/起点/MSE/LR及局部补救网格，不延期或改teacher救分；局部失败不能否定全部3D。全过亦只有限可行性，创新与外部/手机仍须验证。

5875参数、解析1080p11.670G卷积MAC（比F0多47%）、49.7664MB两RGB帧FP32持久状态，不是零额外开销/完整内存或手机速度。八GPU当前满负荷，本轮只CPU2线程/nice5，不占GPU。所有窗口/权重/运行数组只在zrh自有data，代码/结果/过程/报告分别小步提交，阶段推送。原主表84值/snapshot003/PDF020、全部旧STOP、最终封存、7号及其他worktree保持，论文goal active未完成。
