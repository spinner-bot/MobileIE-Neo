# TF1：单一有界传输状态及匹配读出检验

2026-12-02；Codex  (sqs_A100)。先于TF1任何前向/新采样登记。仅检验candidate001组合，不恢复R64/L1/CF1/NT1等固定网格，不声称新方法已成立。

**固定结构/起点。** 5193参数：R44两seed原F0全部4075权重与1135以下实际1118新参数，全部活动；不恢复任何资格权重/optimizer。旧R43 head RMS作为单位R，非噪声标定。8通道quarter有界投影/自由GRU、DW3/PW8预测±2 quarter像素位移、越界回退当前、首次previous=p，细节见candidate001。field末层和readout末层权重/bias均0；其余PyTorch默认初始化seed3160+model_seed，同seed四模型完整deepcopy同一组权重，区别只square/factor读出与current/causal状态使用。square用a(z+δ)²+b，factor用az(z+2δ)+b，δ=R upsample(readout(h))。两者初始/一阶相同，差aδ²；不是新公式或无偏后验保证。

**人工资格。** CPU2/interop1/OpenCV1/nice5，CUDA不可见，FP32确定性；F0 seed0，seed3150人工B1T4/32×40 bright target，原定义gamma2.2*.35、Poisson20、read.008、clip/uint8合成low。初始两kind×两route对原F0最大差≤2e−5。每kind/route各3个丢弃Adam更新（新参数1e−3、原骨干1e−5，beta.9/.999/eps1e−8/wd0/globalclip1，RGB MSE），共12；最后readout/candidate/field梯度有限且非零，所有活动梯度和参数有限，记录延迟解锁，不假称初始化所有上游都有梯度。资格状态全部丢弃。用更新后的因果模型核past像素梯度>0、current他帧梯度0，stream/batch/reset≤2e−5、未来不改前缀、state范围[-1,1]（容差1e−6）及2560B；同一z/δ的square−factor对aδ²误差≤2e−5。失败保留、不放宽阈值/追加资格步数或数值网格。

**有限训练。** 人工资格通过后fresh原F0与新初始化，四模型square_spatial/square_causal/factor_spatial/factor_causal×两seed各512共同步，合4096更新/32768学生图和state-cell帧，无teacher/GT flow/额外loss/伪标签。Pool8不变，sampling_seed2001/data_step42000..42511、B1T8/128，50/50 SYN/ND；两个模型seed也复用同输入。raw RGB MSE，全部状态窗口内BPTT不detach；推理才detach。Adam/分组LR/clip同资格、常数LR；每seed唯一final512，不选best/长度。RAM≥8GiB/cache≥2GiB。所有GPU当前满载，本协议CPU2/interop1/OpenCV1/nice5、CUDA不可见，不中途改设备/重复任务或以墙钟截止。非有限立即留失败，无科学自动重试。

**完整任务评价。** sampling_seed2000/data_step43000..43015，16T8训练场景窗口（8SYN/8ND），同输入/GT供两模型seed。16臂：F0及其FB/DIS；square_spatial及其FB/DIS；factor_spatial及其FB/DIS；square_causal/同权重current/同权重zero-offset；factor_causal/同权重current/同权重zero-offset/同权重square-readout。后三个同权重干预各自从窗口首帧重置；factor_square复用同一次原z/h/δ，仅额外decode，因此状态完全相同，不能把其函数破坏本身当独立机制证据。独立训练square_causal控制也须过。

原.5递归、各空间底座自己raw的FB/DIS、共同GT估计参考/8px边界/空域记录/PSNR120封顶/SSIM/edge/flicker/时间定义不变。共512序列/4096逐帧/64域seed均值，480窗口配对/60门。共享每已训练模型的encoder于其干预：1280 encoder图（含F0256）、2560 decoder图、2304 cell帧；1344部署双向对/112共享参考估计对。source/不同场景数/所有首帧与越界完整保留，非独立DEV/自然夜间/最终。零offset仍执行field计算再置0，不能据此干预计时声称少成本。

**60必要门。** 每SYN/ND×seed逐一：(1)square_spatial/factor_spatial/square_current/factor_current对F0，均值PSNR≥−.10、最差窗≥−.75，共16，无时间阈值；(2)factor_causal对factor_spatial及factor_current，共8，均值≥−.05/最差≥−.50、E比≤.95；(3)factor_causal对factor_zero，共4，质量同(2)、E比≤.98；(4)factor_causal对独立square_causal及自身factor_square，共8，同(3)；(5)对F0/square_spatial/factor_spatial各自FB/DIS，共24，质量同(2)、E比≤.90。全部通过才值得另登记正式/完整成本/外部验证，仍不等于创新或手机成功。任一失败停止本固定8ch/Q4/±2/自由cell/因子读出/初始化/单位/目标/预算/LR及width、offset、teacher、长度、seed或读出局部补救；不追加DEV/失败成本/手机，不推翻全部状态/因子读出方法。

**成本/产物。** 1080p持久state4147200B，总5193参数，Conv约8.068G，不含pool/warp/非线性/工作区，不能当完整速度。0flow部署指不调用外部经典flow，内部学习位移与warp必须计费。四固定PNG：64均值、60门、全部480配对、首SYN/ND末帧×两seed16臂联系图，实际阅PNG，PDF仅导出。保留全部输入/GT/预测/唯一最终/进程终态，运行资产只zrh自有data，代码/结果/过程/报告分开小步提交、阶段推送。原84/PDF020/封存最终/7号和其他worktree保持，论文goal active未实现。
