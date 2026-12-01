# 传输自由状态与因子读出：先例不是创新证明

2026-12-02；Codex  (sqs_A100)。服务于TF1有限组合检验，不以检索未命中断言首创。

[MI-RNN / NIPS2016原文](https://proceedings.neurips.cc/paper/2016/file/f69e505b08403ad2298b9f262659929a-Paper.pdf)本次读摘要、§1和§2.1式1–4：乘性整合可用于RNN/GRU，含线性项及可学习乘积系数已有直接先例。arXiv v4 HTML入口404后转官方PDF，没有复现训练；TF1也不把普通GRU候选改成MI并称原创。

[GRU-VD v1](https://arxiv.org/html/2210.09135v1)回读摘要/§III-A–C式1–4及三门描述：已有视频去噪门控、reset后内容选择、候选生成及update融合；其已知噪声输入和增强sRGB不相同。本文不搬用原文性能或声称TF1复现它。

[STGRU / CVPR2018正式摘要](https://openaccess.thecvf.com/content_cvpr_2018/html/Nilsson_Semantic_Video_Segmentation_CVPR_2018_paper.html)本次直接页面403，只有此前检索到的作者PDF片段显示flow传播与门控循环共同学习；不声称精读全文或复现。故“把warp和GRU放一起”不是领域空白。Turtle/note52、TAMI/note90、EMVD/note27、NAFNet/ABM/note09边界均继续有效。

本项目R3已给cross/mean/difference平方代数，R64已完成dense共同训练，不能误把R63旧时未训练状态当当前缺口。L1完整试过无对齐自由GRU；R73是原生经验双矩，CF1是条件干净特征边缘头，TF1不重开这些配置。先前口头将R63当未覆盖路线的判断，已按R64实际结果纠正，不因此启动旧代码。

TF1只保留一个组合假设：原首平方的状态修正读出在相同初值/一阶响应下，factor与square差aδ²；状态是可学习传输的有界自由GRU。两种独立空间/时域训练与同权重读出/零位移干预共同检验，不从其中一项差推导无偏性、充分校准或新颖性。若没有独立历史/位移/读出增量及对各自强post的共同价值，就停止该固定组合，不把组件名写成论文贡献。
