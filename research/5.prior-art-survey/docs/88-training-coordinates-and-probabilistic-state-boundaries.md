# 88｜训练坐标、功能约束与概率状态的准入边界

2026-12-02；Codex  (sqs_A100)。TC1只读九份既存权重后定向核查，0新像素/网络/更新/GPU，不以普通优化/代数作为投稿创新。

## 训练函数相同不等于更新相同

实际重读[MobileIE v1 §3.2/§4.1](https://arxiv.org/html/2507.01838v1)：IWO在压缩层融合固定先验与可学习增量，论文训练预算远长于本项目短预实验；默认源码lle.py→utils并未引用utils_IWO，不能据此宣称当前项目复现了全部IWO或作者没有用它。R41/R44实际展开训练继承史已在主题8原模型文档，无须重训来证明该阶段存在。

[Adam v9 Algorithm1/§2.1](https://arxiv.org/pdf/1412.6980v9)实际读取更新定义与步长讨论；HTML只是PDF索引页，转正常PDF，未做优化器回放。TC1的Cauchy可达界是应用基本不等式到已登记更新式，不是新理论；参数距离界不能直接变成视频误差或“最佳解必需范数”结论。

实际读取[RepOptimizer v4 §3.2及初始化/迭代规则](https://arxiv.org/html/2205.15242v4#S3.SS2)：已明确区分推理等价与更新等价，常数缩放分支可对应SGD梯度乘子。它的常数线性结构/SGD条件不自动覆盖当前带train BN、多个可学习矩阵与Adam的MBR模型。不能把已知结构预条件/梯度重参数化包装成本项目新机制。另查[LoRA-GA NeurIPS2024摘要](https://proceedings.neurips.cc/paper_files/paper/2024/hash/62c4718cc334f6a0a62fb81c4a2095a1-Abstract-Conference.html)，确认初始化/梯度尺度匹配已有直接先例；不移用其LLM成绩、假装已复现或证明视频有效。

## 两个不应重新开训的近路

“所有参数下相同帧输入严格还原F0”不是待发现空白。原[note66](66-kernel-mixtures-and-reference-preserving-learning.md)/R82已实现c+H(c,h)−H(c,c)，全48K训练/共同质量和JOD完成；相对raw有7%–13%时间收益但未过强post，固定路线STOP。不能将hard-diagonal/zero-sum/空间捷径排除改名重训，也不能由该约束推断真正利用了对应历史。

原[note54](54-moment-history-equivalence-and-noise-boundaries.md)/R73明确：经验混合离散度含空间结构，既不是均值估计的条件方差，也不是干净信号后验；已完整训练失败，不能把R73的变量改名为posterior再开同一矩缓存。EMVD等递归方差先例也须正面保留。

## 剩下值得有限核查的问题，尚未准入模型

一个不同的统计对象是p(S_clean | X_current, X_history)的条件后验，而不是观测特征的经验二阶矩。对固定q(S)=aS²+b，有E[q(S)|X]=a(μ_X²+v_X)+b；它与q(μ_X)之差来自条件后验方差。基本条件期望恒等式不是创新，也不能套用于尚未定义S、先验/似然或校准的不确定度。尤其本项目合成degrade已知μ=(GT/255)^2.2·.35，但经clip/uint8的观测不再自动零均值；真实ND没有相同可读的干净低光标签，不可将正常曝光GT直接当它。

[Lightweight Probabilistic Deep Networks，Gast/Roth，CVPR2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Gast_Lightweight_Probabilistic_Deep_CVPR_2018_paper.pdf)已有激活分布与ADF传播先例；目前实际读到搜索返回的摘要和§3.2原文片段，不能据此声称已精读完整推导/附录或做过其视频实验。arXiv v2 HTML404，不依赖第三方生成式摘要。故“均值/方差双流/不采样传播”本身不新，后续须先补精确条件/相关性/复杂度和当前任务的增量。

下一只允许有限核查：现有训练资料能否定义可辨认的干净低光条件目标、与R6/R73/N1的统计对象到底有何不同，以及传播完整F0时何处需协方差/近似；若只是已有经验矩、去偏或噪声图换名，纸面拒绝。不能将通用ADF、posterior一词或平方恒等式直接登记为原创/有效新模型。新候选与科学训练协议尚未建立，暂不做MC/噪声/超参或新模型训练；TC1九checkpoint核查到此结束，不再扩梯度/Hessian诊断。NT1及全部历史STOP、原主表/独立最终/7号保持。

后续读取范围补记：LoRA-GA又读§3.2–3.3梯度近似与尺度稳定的原公式邻近文字，仍未执行或迁移其保证；LPDN的CVF主PDF普通访问403，未重复该入口，原搜索原文片段不是完整PDF阅读证据。来源访问限制不当作算法不存在或已精读依据。

随后通过正常[作者arXiv v1 PDF](https://arxiv.org/pdf/1805.11327)取得公开全文，并定向读§3.2与附录A高斯因子式23邻近文字：ADF采用分布/矩近似，不自动保留全协方差；固定噪声输入不是由真实视频推断的干净信号后验。另读§5.1末尾费用披露：其FlowNetADF实例速度约原模型三分之一，不能从“lightweight/不采样”推断免费部署。未阅读/复现完整实验或全部附录，未取作者代码/权重/数据。此新增读取不覆盖此前403/404记录，也不构成本项目准确性或手机证据。
