# MIE-0127｜AWB-Framework：MobileIE 组件的光照方向估计迁移

Codex  (sqs_A100) <langxibielangle@qq.com>；2026-12-02。有效目录v5序34；科学截止2026-11-17，实际读取/数据主源取得日期另记。Gate2以本目录签署和全局顺序日志为准。

## 1. 结论与证据范围

这个项目把 MobileIE 的组件用于自动白平衡中的**单图全局光照方向估计**，有明确代码继承；其正常输出是三维颜色向量，不是增强后的RGB图像。它为二期研究提供了“从小骨干预测颜色控制量”的具体迁移参考，但没有视频状态、时间监督或时序/手机性能结果，不能作为已解决视频闪烁的工作。[C01–C04]

固定 [ChunxiaoLe/AWB-Framework](https://github.com/ChunxiaoLe/AWB-Framework/tree/8f3d1307d974bad7c924edd3ba608b1cdc7741bb) 的24文件全部取得并全文静态读；ZIP36562B、CRC/逐文件SHA均核实。只有源码、README和环境/配置，无模型权重、正式论文、指标表/运行日志、图像或数据原件，无可假称实际查看的关键图。没有执行外部源、导入模型、安装依赖、训练/推理、GPU或Gate3。[C01]

本项的“分析完成”只可能指完整可得固定代码与适用主源的审查。固定包中的配置/导出/评价问题也必须完整保留，不能因为代码不能直接支持复现就修源码后冒称复现，也不把它们等同原 MobileIE 官方实现失败。

## 2. 与 MobileIE 的确切关系和任务改变

`model/MobileIE.py` 通过registry注册MobileIENet。对已关闭MIE-0002的固定官方7030d125…源码作只读语法树对照：MBRConv5/3/1、FST/FSTS、DropBlock六类与官方utils逐类相同（忽略源码行位置）；这里的MobileIEISPNetS也与官方ISP slim类语法树相同。证据见 [concordance003](../docs/official-code-concordance003.json)。这证明具体代码对应，不证明作者身份、授权关系、最早公开日期或已发表后续。[C02]

正常forward保留三通道RGB头部、两段FST、多分支卷积和通道/空间注意力。尾部却改为 MaxPool8→MBR(channels,64)→ReLU→Dropout(.5)→Conv1×1(64,3)→ReLU，空间求和后L2归一，输出`[B,3]`光照方向。默认输入128×128，输出不保留逐像素纹理和亮度幅值。FST仍是同一特征的两个标量倍数相乘加bias，非跨帧输入或历史状态。[C03、C04]

Trainer只把img与illumination label送入角度损失；解包出的img_gt未进入损失。`forward_warm`虽定义了DropBlock且绕过注意力，Trainer未调用；ColorUniformityModule、MultiScaleFeatureExtractor定义但未在默认网络实例化，`awb`/masked_rgb_mean等被导入却未走正常forward。不能把这些注释/备用模块记为模型已完成的贡献或额外计算。[C04、C05]

全局角度目标忽略光照向量的正比例尺度；因此低角度误差不等于曝光/亮度恢复、局部照明正确或自然视频稳定。`ops.awb`只提供除通道光照、按样本最大值再归一的辅助函数，训练/测试主流程不调用它；输入张量还经过gamma，未来若使用该helper需先统一线性/非线性色域，不能由向量结果直接推出增强画质。[C05、C06]

## 3. 重参数化、成本和启动契约

### 3.1 当前 slim 目标不对应 AWB 网络

训练头部首层核应为`[C,3,5,5]`，但`slim()`仍构造MobileIEISPNetS，其头部需要`[C,4,5,5]`；尾部为PixelShuffle2与3→3图像卷积，默认C12时输出`[B,3,2H,2W]`，不是训练的归一化`[B,3]`。遍历模块复制融合权重后直接load_state_dict，没有三/四通道适配或AWB尾部对应；首层尺寸差本身已使这一直接加载契约不成立。仅是固定源码的符号形状核查，没有实际运行报错。[C07]

单个MBR的BN融合使用running_mean/var，适用的是匹配eval统计的条件，不自动等价于训练批统计；本包没有AWB slim等价测试、导出模型、手机时延或能耗数据。不能从组件可折叠推导完整AWB导出已可用。[C07、C08]

按默认C12、rep_scale4的显式层定义手算，**未折叠训练网络**可训练参数228055，分项/公式见 [cost002](../docs/static-contract-and-cost002.json)。这不是运行模型的numel检查，也不含BN缓冲、激活或数据/输出路径。它与原 MobileIE 4075这个部署口径不能直接相除作效率排名；当前AWB slim不对应，更没有实际完整部署成本。[C08]

### 3.2 固定仓库的流程问题

| 路径 | 静态发现 | 结论边界 |
|---|---|---|
| dataset包导入 | init引用gehler_dataset/nus8_dataset，24文件树均没有这两个模块 | 自包含固定包的默认数据导入有阻断；外部另行安装/补文件未给，未运行 |
| 配置/保存 | opt_format直接mkdir，包未带experiments父目录；Trainer读args.save_dir而parser只设置save_model_dir | 单独补目录也不能自动解决保存属性不一致 |
| Test配置 | `--task test`读取config['test']['save']，默认YAML无test；路径默认是他人目录占位 | 不能当可直接执行的已验证测试命令；本次未访问该路径 |
| 预训练/选择 | pretrained为bool却作为torch.load路径；type/init等参数未接入所称导出控制 | 不据命令参数名字推已实现路径 |
| 早停 | best_weights仅state_dict().copy，没有显式逐tensor clone/deepcopy；磁盘best与min_delta判据另行维护 | 未证明独立历史权重快照/恢复正确，也不称真实训练已发生该问题 |
| 评价 | Tester把loss tensor直接加入Evaluator，无item/cpu转换；batch>1时一条batch均角误差代替逐图error | CUDA到NumPy和逐图percentile有条件风险；默认test_bz1不消除前者 |

[C09–C11]。README示例的models/create_dataloaders、environment.yaml与实际model/build_dataloaders、environment.yml也不同。环境文件仅原样阅读，不使用其prefix或他人环境，不修复/执行这些第三方文件。[C17]

## 4. 数据、监督与比较有效性

### 4.1 原数据来源与本地派生缺口

本项目README链接Gehler/ColorChecker、NUS、Cube。已分别正常GET取得官方网页原始HTML和NUS README，四份全部到EOF/长度/SHA一致；Cube工具renderer403另存，而普通GET200的正文确有相应数据说明，不能把一次renderer失败当成原网页不可得。[C12]

SFU原始说明为568照片/两Canon、最少处理的线性12bit PNG，黑位仍须处理、色卡用于光照GT。NUS原始页/README区分RAW、线性PNG和相机JPEG，强调各相机dark/saturation与色卡坐标，八个主要相机另附NikonD40。这里读取的是未随包提供的npy/GT/mask；`process_nus.py`实际上只是文件检查器，不能证明RAW到这些npy的预处理。黑位、通道顺序、mask、真实fold/sceneID均未用数据核验。[C12、C13] 来源：[Shi-Gehler](https://www2.cs.sfu.ca/~colour/data/shi_gehler/)、[NUS原始说明](https://yorkucvil.github.io/projects/public_html/illuminant/illuminant.html)、[NUS README](https://yorkucvil.github.io/projects/public_html/illuminant/readme.txt)。

Cube官方描述1365室外照片，Cube+另加342室内/夜间；它们仍是光照标定照片，不是动态视频。要求减黑位2048、去饱和、评测前屏蔽右下校准物，并说明数字文件名与GT行对应。当前CubeDataset定义了遮罩辅助却未调用，实际仅做黑位/裁剪/归一；若输入未事先屏蔽，会引入校准物提示。**原输入/预处理未附，所以不能认定所有历史图像未屏蔽或已实际泄漏。**[C14] 来源：[Cube/Cube+官方说明](https://ipg.fer.hr/ipg/resources/color_constancy)。

固定24树没有LICENSE/NOTICE；数据主源适用段和NUS README没有完整明确的图像再分发授权。引用要求或“RAW可重处理”的说明不替代所有预期使用权。这里只记录权利未知，不作法律有效性/合规结论，也没有下载图像、云盘或权重。[C17]

### 4.2 划分和增强实际做了什么

默认配置为NUS exclude SonyA57：其它七相机目录全部txt记录用于训练、目标相机全部txt作val/test。`folds='all'`也走同一个字符串分支，没有单独实现“全部训练”；单相机代码用fold1–3，但注释写0–2。txt聚合没有去重或图像场景重叠检查，尚无实际fold文件；不能认证相机独立场景泛化，也不能直接判定已经重叠。[C13]

ColorChecker直接用MAT的fold索引，YAML0和README/注释1–3必须区分；Cube按数字ID≤1000训练、>1000测试，GT按数字减1取行。缺GT行时只跳标签，没有同步移除文件，存在条件错位。打印“AVERAGE ACROSS FOLDS”并未遍历所有fold/相机；没有独立test-dev分离，Trainer把构建出的test_loader用于选最佳/早停，不把它称独立最终测试。[C13–C15]

输入经历逐图最大值归一、NUS/CC的mask、128×128缩放、gamma1/2.2；训练又独立随机crop、±30°旋转、flip和每通道.6–1.4颜色缩放。实际只缩放输入，illum标签同乘，派生img_gt不乘；文案“img与img_gt同时缩放”与实现不同，但当前loss不用img_gt，不能因此直接判角度监督错误。随机照片增强也不等于学习了连续曝光/色温轨迹。[C06、C15]

LossIllum为归一化点积→clamp(±.999999)→acos转度→batch平均。其理想同方向的静态角度下限约.081°，不是实测误差。Evaluator计算mean/median/trimean/best-worst quartile/95percentile，但输入若为batch均值或设备tensor就不自动具备标准逐图意义；无自报结果表可用于胜出结论。[C06、C11]

## 5. 对照片扩展视频的价值、限制与待检验问题

有价值的是**任务契约分解**：MobileIE组件能接全局照明预测头，能把颜色方向与像素增强分开观察；原位颜色状态是否足够、光照变化和相机色域如何区分，是有据可问的问题。没有证据表明本仓库训练出的模型有可复用权重、优于原骨干、保持细节或在手机更快。[C18]

不能直接迁移：单光照方向当成局部增强/多光源真值，独立照片角误差当视频稳定性，未折叠训练参数当部署参数，原MobileIE ISP slim类当本AWB导出，或从静态初始化/目录元数据推定最早科研优先权。[C07、C08、C18]

可证伪候选仅交接，不执行：[C19、C20]

- 同一MobileIE骨干，比较全局颜色向量与局部增强系数能解释的闪烁成分；固定色域/相机/曝光，分别报告颜色方向、亮度、纹理与运动对齐时间质量，不能以角度改善替代图像恢复。
- 若后续研究颜色状态，先有当前向量、固定EMA和已知曝光/色温控制；真实切换/多光源/遮挡分列，不能把低变化误判成跟踪真实照明成功，也不重开主线已停止的相似网格。
- 任何AWB部署候选须先构造**与向量输出一致**的折叠图，保留eval统计和相同预处理，验证函数契约后再测完整设备成本。此仓库现有slim不能直接充当成功导出证据。

这些问题尚未经过全部队列综合和新颖性审查，不提前定为论文方向。Gate3只在下一阶段实验分支任务开展。

## 6. 缺口与解锁条件

缺实际权重/训练曲线/逐图error、正式论文与指标表、图像/预处理/原fold和mask、完整许可、可用AWB slim/导出、真实设备成本和视频证据。取得这些可追加复审，不回写当前固定结论。代码启动/保存/评测的静态缺陷需独立修复和验证才能谈运行结果；本次仅在工作站衍生目录分析，第三方原件和旧资源不改。

完整路径与主张见 [reading-notes](../docs/reading-notes.md)、[33后顺序开始记录](../../../../catalog/analysis-log.jsonl)、[source manifest](../../sources/manifest.json)、[claims](claims.json)。公开固定代码的机制/契约/缺口已经可审查；是否签充分证据通过另按只读Gate2逐条审查，不能将它扩写成性能或科研成果认证。
