# NT1：原生第一层时间支持的有限预实验

2026-12-02；Codex  (sqs_A100)。首次新前向/训练/采样前登记。[先例87](../../5.prior-art-survey/docs/87-function-preserving-multirate-and-native-temporal-support.md)。不主张普通时空卷积新颖；本轮不等于正式方法训练/论文成功，不重启旧R5/R63/R64/V1/M1/L1或任何已停止网格。

唯一假设：在原模型第一次PReLU/FSTS之前，以可学习原生Conv5读取当前与两过去低光RGB，是否比原粗状态路径更直接地获得有用额外观测，同时保住原恢复能力。第一Conv由3→12变9→12，旧→新打包；两过去tap权重0，当前tap和bias完整继承F0，其余原模型全部继承、共同训练，不加新非线性/flow/门/loss。启动缺帧复制本序列首帧，未来0、历史至多两帧。没有low-res池化或隐状态，原两RGB帧是全部持久状态。

三独立训练臂同seed起点/每步相同low与GT：plain原F0；self完整新卷积但三输入均当前；causal真过去。self保留相同5875参数/实际计算，但只能识别tap之和，折叠后有效4075函数自由度；不能说完全等函数族或优化等价。完全相同Adam学习率在self冗余参数下可有不同有效更新，此限制显式保留，plain独立控制同时必要，不开展逐bit优化器回放或按效果改LR。causal_current将训练后的causal在同帧输入下评价，不能代替独立self。

有限CPU资格仅人工B1T5/H32W40、seed2802、原F0 seed0：初始plain/self/causal等价≤2e−5；self三tap和fold≤2e−5；固定1e−3过去tap扰动后流式/批序列≤2e−5、无未来影响、past输入梯度有限非零、self非当前输入梯度0。三个臂各一丢弃Adam1e−5 MSE更新，检查有限损失/梯度/参数、实际past tap任务梯度非零；全状态丢弃不继承。最多这一个形状/扰动，不扩精度/形状测试。未通过则记录实现故障、先修正确错误，不科学重试。

资格通过才启动一个CPU数值worker：Torch2/interop1/OpenCV1、FP32确定性、CUDA不可见、nice5；内存可用≥8GiB、自有缓存剩余≥2GiB。训练完全沿用Pool8的57SYN/12OLiVES train来源、T8/128、B1、偶SYN奇ND及已登记退化/增强，复制采样器只换ROOT导入以免引入IVM包。训练sampling_seed1981、step32000..32511（512共同步），两原F0 seed0/1使用**完全相同**批序列，三个臂也共用，不以两seed充独立数据；学生初始继承官方LoL+项目8K。原raw输出对GT mean平方误差，fresh Adam(lr1e−5,betas.9/.999,eps1e−8,wd0)，全参数globalgradclip1，不继承moments，不换课程/teacher/额外稳定性项；仅保留每臂唯一512最终。总3072更新/24576学生帧；不挑best，不按墙钟截断或因部分排名加训。非有限即停并保留失败，不改步长救分。

固定训练场景探索评价sampling_seed1980、step31000..31015，16唯一T8/128窗、8SYN/8ND draw，模型seed0/1复用全部low/GT。实际不同来源数从清单报告，两个模型seed不是独立场景。11输出：F0/F0_FB/F0_DIS，plain/plain_FB/plain_DIS，self/self_FB/self_DIS，causal/causal_current。FB/DIS沿旧.5递归，各从自己的raw clip输出估计部署field，GT仅共同指标。三个空间参照各两个post，不能只挑原弱模型。全部352序列/2816逐帧/44均值，1280骨干输出帧（五网络路线×16×8×两seed），1344部署双向对，112参考估计双向对跨seed共用。PSNR120封顶先定并记触发；保留SSIM/edge/flicker/Etemp、越界/所有逐帧和逐窗，相关训练窗不是独立DEV/最终。

必要门逐域/模型seed四组全部分别执行：(1)plain、self、causal_current各对F0，均值ΔPSNR≥−.10dB且最差配对窗≥−.75dB，共12；(2)causal分别对独立self及同权重causal_current，均值Δ≥−.05/最差≥−.50且组E比≤.95，共8；(3)causal对F0/plain/self各自FB/DIS，质量同(2)，E比≤.90，共24。总44门，任何必要门不满足，本固定三tap/Conv5/512/起点/GT-MSE/LR配置不进入正式训练、DEV/外部/手机；不延长、换tap/宽度/初始化/teacher/监督/seed局部救分。预算小，失败只限本构型/预算，不能推出一般3D无法训练或全部原生历史无信息。全过也只是有限可行性、还需可验证创新准入；已知卷积不能自动成为论文主贡献。

参数5875（+1800），卷积5628HW+144/1080p11.670GMAC，比F0高47%，仅省外部flow的可能不能叫整体降本。两历史原生RGB FP32为6HW×4B/1080p49.7664MB，加上原特征/打包/复制/非线性/工作区等；无手机/完整峰值或延迟证据。算法资格/研究总耗时不是部署FPS。

完整后四图：全44均值、44必要门、全部逐窗历史/强post配对图及首SYN/ND窗末帧×两seed11输出contact，PNG实际查看/PDF只导出。源/训练/结果/过程/报告各自小步提交、阶段推送。全部权重/窗口/预测资产只经自有.cache，不碰封存最终、SDSD official test、7号或其他worktree；原84值/snapshot003/PDF020及所有旧STOP保持，长期论文goal active未完成。
