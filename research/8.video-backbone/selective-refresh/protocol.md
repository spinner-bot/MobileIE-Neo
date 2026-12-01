# C1：固定预算的局部非线性骨干刷新筛查

2026-12-02；Codex  (sqs_A100)。先于新原型前向、真实像素读取与评分登记。[直接先例及边界](../../5.prior-art-survey/docs/85-selective-refresh-and-noise-truncation-boundaries.md)。仅一次CPU训练场景可行性筛查，不主张创新，不复现DeltaCNN速度，不解除任何旧STOP。

## 固定算子与控制

原seed0/1的R44 F0完整4075参数冻结。prefix=head+body，原生空间支持半径4；readout=原全局channel attention、空间attention、tail。首帧完整prefix初始化，后续只重算选中32×32瓦片及其4像素halo，在真实图像边界截断；用原prefix对实际patch计算，裁中心写入body缓存，再全帧readout。局部卷积不是整帧计算后mask，所有patch重复/裁切/复制都保留。非线性内部缓存代替部分重算是本次检验的信息/执行变化，不加EMA、RNN、flow或训练。

输入128×128共有16瓦片。每帧只更新4个，即固定25%。delta检测：当前low做4×4平均降采样，各瓦片得到3×8×8描述，与该瓦片上次被刷新时的描述计算均方差，稳定降序取前4；同分按瓦片索引。只读取low，不能使用GT/当前完整F0或未来决定mask。descriptor的基准随选中瓦片更新，避免只比较相邻帧而忽略慢变化；没有可学习阈值或额外最大age规则。逐帧保存16分数、选中索引和各瓦片age。

六输出：F0、F0_FB、F0_DIS、body_delta、body_cycle、rgb_delta。body_cycle同prefix/readout/25%预算，但每帧按索引循环更新连续4块，四帧覆盖一次全图，作为同成本级别的无内容检测控制。rgb_delta复用F0实际完整逐帧输出，只在同body_delta的mask内刷新RGB缓存；它是明确额外完整CNN的机制控制，不能当成与body_delta同计算。body_delta与rgb_delta的检测描述、mask和时间基准相同；body_cycle只改变调度。没有对body或RGB做加权平均。

F0_FB/DIS使用各自原RecursivePipeline/.5，自己从F0输出估场/递归；不是GT场部署。raw prefix/body/readout保持未clip；输出评分clip[0,1]，RGB缓存保留未clip F0。第一帧等价原F0是实现要求，不是质量成功证据。

## 有限资格与固定数据

CPU2/inter1/OpenCV1、FP32、确定性，CUDA_VISIBLE_DEVICES为空，不使用GPU。先一个seed的人工64×96三帧fixture：分段dense等价、全瓦片patch写入等价、局部任意mask的被刷新body等价、首帧/重复当前、reset重放、改变未来不改前缀、原参数不变。等价容差atol/rtol均2e−5，禁止为真实分数修改。记录实际原F0完整图、完整prefix图、部分patch、readout及Conv MAC；人工图计数另列，不说零CNN。不训练或产生可继承权重。

资格通过后原Pool8：sampling_seed1960、step30000..30007，共八唯一T8/128窗，偶SYN四窗、奇ND四窗。只用原57SYN/12ND训练池，两个F0种子复用完全相同low/GT和窗口；不增加源或读取任何DEV/独立最终。种子和场景不是独立样本数量。所有源、八帧身份、low/GT摘要与实际输出保留自有data。

两个seed×八窗×六输出=96序列/768逐帧/24域seed均值；四域seed组各四窗。F0实际完整128图；两个body路由另32首帧完整prefix、224部分帧/896真实patch、256全帧readout，不能把patch称完整骨干图。经典部署224双向对，GT共同指标56双向对跨seed复用，仅指标用参考图像估计的FB，不是真实运动标注。所有计数资格另列。

原RGB PSNR(上限120并记录触发)、SSIM/edge/flicker及共同参考接受域Etemp全保留；首帧保留，空时间域不跳过。每组等窗口均值，不将分辨率/片段不同的旧表直接拼成主表。无JOD/外部/手机/最终。

## 事前必要比较与止损

body_delta对五参照F0、F0_FB、F0_DIS、body_cycle、rgb_delta，在四域seed组分别要求平均PSNR差≥−.05 dB、最差窗口差≥−.50 dB；Etemp比分别≤.90、1.05、1.05、.95、.95。共20比较全部通过才有质量资格；同mask RGB控制的计算不同，不能将其差异解读成纯同成本因果。全部例外与单项正例保留。

另按实际patch尺寸/首帧/全部readout算Conv MAC，body_delta每窗相对F0≤.65为必要算术投资条件；这不是速度、能耗或手机条件。只有全部质量与算术条件满足，才另登记固定完整流水线CPU配对计时；当前一次质量运行的顺序/加载/流场耗时不当速度证据。更后续的机制、学习、长视频、外部和手机亦需独立登记。

任一必要条件失败，停止本固定25%/32瓦片/4×4描述/mean平方变化排序/缓存位置/无对齐/调度及其参数或训练补救网格，不加flow、age、mask平滑、budget、teacher或长度救分，不扩大失败成本/DEV/JOD/手机。仅否定本有限实现/预算，不否定所有稀疏网络。通过也不是原创方法，仍需相对CBinfer/DeltaCNN的具体差异及更强证据。

完整结果后固定四图：全24均值、20必要比较、全部40配对点及固定SYN/ND各首窗末帧×两seed的全输出联系图；PNG实际审阅，PDF另导出。代码、过程、结果、报告分别小步提交/阶段推送；源冻结后不改数值，异常保留，不科学重试。大资产自有data，原84值/PDF020/独立最终/所有旧STOP/7号与其它worktree保持，长期目标active未完成。
