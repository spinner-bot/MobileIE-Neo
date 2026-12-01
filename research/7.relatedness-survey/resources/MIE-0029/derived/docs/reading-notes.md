# MIE-0029 阅读与核查笔记

2026-12-02T03:14:27.845070+08:00；当前有效序32、目录v4。G1-A0003通过且hold释放后才恢复本项。本文为arxiv2611.00974v1，原件6110283B/13页；全1165行含附录/114参考已读，Fig1–7及Table1/计分公式所在p2–7实际看，contact仅导航。历史hold前reading-progress另存，不冒称当时已完成。

## 身份、结构与MobileIE语境

primaryarxiv为Oct31v1、20作者，Jin Young Lee与旧索引J.E. Lee归同人别名；不由引用条目的CVPRW/Toappear推定本报告已正式发表。p5明确Fanis/FastSHADE使用MobileIE[105]的MBRConv训练多分支、推理折叠；相关专门文献MIE21已结项，但本报告非独立视频模型。p6/ref63的TeamPAK论文与具体实现经A3新增为130/131；仅当前报告所需的公开学生类/元数据/许可在本项对照，不替代它们未来各自Gate2。MIE115是既有通用转换工具项目。

## 数据与信息边界（p2–3，L99–178）

每场景20张burst均值作为clean目标，RAW用Camera2抓取再经关闭去噪的经典ISP到RGB；1000多场景、4000×3000、约650训练，其余验证/测试。剔除失焦及OIS错位图。此为单图监督去噪，20张目标构建不等于模型有20帧输入/未来帧；也不构成自然动态视频、运动对齐和闪烁评估。传感器具体型号/ISO曝光/确切划分sceneID/许可/与额外SIDD-MIDD重叠及ISP细节仍需数据审计。Fig1只是同场景原始/去噪示意，不作时序证据。

## 测试与数字（p3–4）

纸面指定Snapdragon8EliteGen5 Adreno840与Dimensity9500 MaliG1UltraMC12，TFLiteGPU；QNN/NeuronNPU仅参考，部分Failed。Table1实际1920×1088，不随意替换为1920×1080。应用Fig2是设置演示，不把示例迭代/初始化数字当七模型真实协议。最终提交给组织者做隐藏测试有助统一测试，不能由此断言所有过拟合、公开可复现与泄漏已解决。

7行/KB/PSNR/SSIM/四硬件列/平均/score逐视觉核录于static-unit-review。TLG28/50.7ms给约35.71/19.72网络fps，不能称两GPU30fps完整视频；TeamPAK最高PSNR37.58但SSIM0.9098不是最高。全部平均列与几何均值四舍五入兼容，原文未明示聚合公式，记录推断而非官方规则。计分视觉为2^(2PSNR)/(C×runtime)，C未给；SSIM不在该式中。TLG MediaTek50.7/18.7约2.71，与正文约2.5仅近似，QualcommNPU46反而慢于GPU28。Z6仅97.3KB仍慢于194KB的TLG；不得用KB等同参数、总MAC或峰值内存。

## 五个方法及训练预算（p5–7）

TLG为三尺度U-Net/转置卷积/局部与全局残差，5000epochs、Adam/L2、64×256patch、5e-4→1e-8。Fanis两尺度AFDB低25%5×5/高75%3×3，SGU/PixelShuffle及MobileIE折叠，额外SIDD/MIDD、80+20epochs/更大patch、噪声自增强/EMA0.999/STE；不从本文验证融合误差或时序泛化。TeamPAK16→256/ReLU/nearest/globalres，教师warmstart、200epochs，报告900teacherMSE+100GTMSE+50GTL1、clipping0.1。Z6宽24/stride2/等形分支折叠/无参数attention，200epochs/L1、384patch/bs8；Deblur/Denoise名称混用不证明新去模糊任务。IVCL为8CSP/64通道/SAFM多尺度2/4/8与全局残差，1000000iterations/bs32/128patch。各额外数据、优化步、teacher/warmstart与模型目标不同，排名不是受控架构消融。

## 适用公开实现的最小一致性核对

对固定fb51d6c学生类130行、完整模型描述JSON及MIT许可实际读：f16→256/nearest/skip/ReLU与p6吻合；forward仅当前RGB、最后clamp0..1，没有历史state接口。Net.learn却只写GT-MSE1000+GT-L1 50，Adam无显式weight_decay，未直接体现900teacher项。可能是通用载体训练钩子而非实际比赛trainer，不能据此指称作者未蒸馏；精确checkpoint、外部训练入口及submission仍未对应。自动描述has_residual_connections=0与源码加法不合，memory字段为参数/缓冲大小而非激活峰值，FLOPs无完整输入协议，不能外推FullHD成本。

四次stride2需要skipcat尺寸匹配；按原代码静态算1080→540→270→135→68，第一上采样136与skip135不等，而1088→544→272→136→68匹配。没有执行报错、不能声称实际导出无外部padding，也不能将此当作者选择1088的已证原因；视频接入须显式审查pad/crop与完整成本。MIT代码许可不等于挑战图像/权重许可证。其余NN上下文/teacher/600统计不在此当独立MIE131完成。

## 关键缺口、反证与研究用途

7排名只有5方法正文；NormalVision仅附录，wurbane只表项。主办方称收了code/executable/factsheet不等于这些已公开。独立supplement/精确7提交、许可/分割、设备型号OS驱动/精度、warmup/重复/温度/能量/内存及完整摄像-ISP-复制-显示编码成本未获本文充分规格。当前官网日程芯片与报告不同，分来源保留，不替换表内实验设备。

可迁移的是实测双平台协议思路、MobileIE折叠部署及训练侧蒸馏/噪声增强候选；不能迁移为时间稳定性或完整手机视频实时的已证结论。未来可证伪问题是：控制学生结构/数据/总训练预算与部署精度，训练侧时间约束是否改善自然动态闪烁而不损空间细节；及固定融合权重/实际pad和端到端I/O后是否仍符合各设备时间/能耗预算。需无时间模块/同权重逐帧对照、额外教师/数据账本、单独启动/稳态成本、空间/时序/运动/曝光/噪声分组。仅候选与控制，不在本阶段执行Gate3。

0研究源码执行、模型构造/加载、推理训练、GPU或数值复现。统计和shape仅对已读表/文字/静态图算术。


## 2026-12-02T04:39:57.550029+08:00｜v5恢复后完整官方协议与空模板阅读

A4已通过冻结并激活134项v5才恢复；官方API五页及terms全部读完，链接的空factsheet PDF四页及tex实际读。完整文本、HTML与模板入口见official-competition/，逐项核对见official-protocol-review004.json。

当前GetData要求FP32序列化、NHWC固定[1,1088,1920,3]和动态[1,None,None,3]，前处理须在模型内；Runtime又明确FP16模式+TFLite GPU delegate用于最终目标测试。两者可分别为文件与执行精度，不能据FP32文件声称各算子或7行结果实测FP32；纸面未给每行真实配置。

数据页列4000×3000的658/50/50；Overview称MAI2021 Dataset而Data写newly collected，原文又引[39]2021报告。没有原数据manifest/sceneID，不认证2026新采集身份或零重叠。质量模型动态空间尺寸，runtime固定1088；未明确质量resize/crop，所以PSNR与runtime不必同一尺寸。

数值页37dB资格线与Table1低于37条目共存；GetData说不给测试图、terms旧文又说给测试图，不能自行调和或据此否定表。模板标题/日期实为MAI2021、空白4页；它列代码/权重/转换/额外数据/预训练/硬件报告字段，不能当2026参赛者已填写或已公开全部7份。Top3公开OSI代码/可执行>=1年是要求，不等于核得实际合规。数据条款用途/notice如实记录，没有下载图像、注册/接受/提交，不作法律结论。

评分代码作为MIE133独立资源尚未深读；本项只核其官方链接和固定来源，不提前其Gate2，也不据源码确定PSNR颜色/裁边/均值实现。旧MAI模板/报告和通用转换器是上下文依赖，不无限展开新MobileIE资源。

PDF提取先试系统pdftotext、fitz均不可用，转用既有项目pypdf完成；无安装/全局环境改动。0研究执行、模型/GPU/训练、Gate3。
