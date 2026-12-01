# DN1：强基线的单一部署精度资格

2026-12-02；Codex  (sqs_A100)。任何新校准像素/导出前登记。CF1等所有STOP保持，DN1只处理原F0，不是失败候选的成本扩展，不修改演示支线或research/6。目的为今后的完整部署比较建立一种可验证精度约束，不作为论文新方法或实际手机性能。

**固定模型及图。** R44 square_mse seed0/1唯一final，原4075参数全部冻结，无新训练。每seed导出一个ONNX FP32图：opset17、legacy dynamo=False、常量折叠、动态N/H/W，NCHW RGB归一化，未clip输出；全6个Conv保留。使用ONNX形状预处理，比较实际图与原PyTorch：同seed固定人工seed2910、B1RGB32×40与128²各一张均匀[0,.2)输入，raw最大绝对差≤2e−4，有限且形状一致。两seed都通过才准校准；不改容差来掩盖失败，机械接口修复保留原失败与重新冻结。

**唯一量化配置。** ONNXRuntime1.23.2标准静态QDQ、只量化全部6个Conv，activation有符号INT8/逐tensor affine MinMax，weight有符号INT8/逐output-channel symmetric，不reduce_range、不挑节点、无QAT/额外equalization。FSTS/PReLU/attention等其它浮点运算保留，必须列出实际图操作；称“6Conv静态INT8 QDQ混合精度”，不冒称全整数模型。校准采用不变Pool8，sampling_seed1993、data_step40000..40003四T8/128窗，2SYN/2ND，同32帧供两seed，无输出/GT选例或DEV。每seed32次原FP32校准forward，不额外训练；全部scale/zero point和实际权重量化轴保留在唯一量化图，不挑best或版本。

**完整任务检查。** sampling_seed1992、data_step41000..41015，16T8/128训练来源窗，8SYN/8ND，两seed共用输入/GT，校准与检查不同抽样。每seed FP32 raw及其自身FB/DIS，INT8 raw及其自身FB/DIS，共六臂；两个post仍按原.5递归、各自raw估计field，保留全部首帧/接受域/越界/估计参考场定义。不用量化GT或复制原模型post字段。原共同GT估计half-FB参考/8px边界/PSNR120上限与SSIM/edge/flicker沿既有定义，不当物理运动真值。

合192序列/1536逐帧/24组均值；512 actual task CNN图、896部署双向对、112共享指标参考双向对。人工资格4PyTorch/4ORT图，校准64ORT图另列，共584检查/校准/任务图；导出器另有实际trace次数须单独记录，不等于训练/速度。三对INT8/FP32（raw/FB/DIS）×两域×两seed共12门，均须组均值PSNR差≥−.10dB、最差窗口≥−.75dB、组时间误差比≤1.05。记录全部配对/组/来源，非独立DEV/自然夜间/最终；任一失败就停止本静态MinMax/all6Conv/S8S8 profile，不扩校准资料/percentile、节点排除、位宽/QAT/新seed网格；保留FP32作为研究参照，不推翻全部量化。全过仅数值资格，不自动准入速度/外部或宣称QNN支持。

**执行与资产。** 自有现有.venv内单独固定7个CPU导出依赖，PyTorch/Numpy等原版本不升级；wheel缓存/临时/导出/ORT校准中间图/预测仅在zrh自有项目data。不会导入第三方TAMI或读取其示例像素。数值worker CPU2/OpenCV1/ORT每session intra2 inter1/顺序执行/nice5，CUDA不可见；校准内部session也必须同限制，验证接口后才能开始。资源RAM≥8GiB、cache≥2GiB。无GPU申请/墙钟截止/自动科学重试。原baseline图和新量化图文件大小分别报告，较小权重不自动等于小图/低工作区/快手机；QDQ可能有转换开销，CPU混合算子不等于Android整数delegate。

**结束证据。** 保存唯一两FP32/两QDQ图、校准/检查来源与预测清单、全部192序列/1536逐帧/24均值/12门/96配对、完整stdout与进程终态。三个固定PNG：全部24均值/12门、全部96配对、首SYN/ND末帧×两seed×六臂联系图，实际审阅；PDF仅导出。图不作视频主观稳定/手机测试证据，0像素最终集读取。代码、数值、过程、报告分开小步提交，阶段推送；论文长期goal active，DN1不能替代原创方法、正式公平训练或完整部署实验。
