# 86｜真实噪声紧凑视频参照与增强域差异

2026-12-02；Codex  (sqs_A100)。SDSD固定迁移表完整后定向核查，不把弱空间迁移、普通压缩或噪声合成自动当作新方法。

[PocketDVDNet原文v1](https://arxiv.org/html/2601.16780v1)实际读摘要、§2.1–2.4、§3设置和局限文字：FastDVDNet结构压缩、去noise-map、真实多成分噪声与Shift-Net教师蒸馏已有明确先例；五帧patch/双级去噪不同于单帧零未来。其噪声模型包含跨帧相关banding，不能将本项目独立Poisson/Gaussian视作同一退化。作者GPU/便携芯片计时不是本项目手机时间，本文未复现其成绩或逐图审阅全文。

通过GitHub连接器只读[作者README](https://github.com/crispianm/PocketDVDNet/blob/46b6e9dfe17529dc8829011e756013a32ed34161/README.md)、目录及commit元数据，固定观察到main为46b6e9dfe17529dc8829011e756013a32ed34161，README blob为6bd465aa15fe0e2aaa5decd2e489c03cb73054c2。仓库提供v1.0论文学生和v1.1修订学生不同来源，README与论文参数/评估数字并不完全同口径；不能混用权重或把仓库新分数当原论文复现。本次未取checkpoint、执行bootstrap/uv sync/训练或导入作者网络。

README明确五RGB帧打包15通道、输出中心，滚动五帧接口原则上有两未来/两帧等待；实际首尾padding/窗口/tile和权重重载仍须核作者代码，尚未资格。GPL-3.0声明保留，未来如引入原文件须带原许可证及来源，不改为本项目原创。

[CVPR2026 RAW手机工作作者项目页](https://lumen-cvpr26.github.io/raw-to-raw-extreme-low-light-enhancement/)只读方法概述：S2D、移动残差块、重参数化、量化已有，且任务是RAW/ISP接口，代码数据标coming soon。本次没有读成可用sRGB公开基线或引用其手机性能到本项目；此前一次PDF403后未继续绕过。

下一有限准备是核一个真实噪声已知视频去噪器的固定推理接口与权重，不先训练新门/状态。若评价增强前后两种顺序，须明列非线性交换、预训练域差异、五帧真实历史和同帧复制控制、额外CNN/未来/等待/完整成本；普通“先去噪再增强”和“增强后去噪”已有先例，不作为创新。SDSD上F0有亮度/颜色偏差的静态现象也不能唯一归因噪声，不能据此按来源调曝光追分。

另回查原[R41展开训练决定](../../4.temporal-consistency/docs/exploration-r41-decision.md)：展开对精度匹配Slim已有约1dB合成质量正信号，现F0本已继承该历史；不能将“恢复MBR训练”重新当未检验新方向或忽略原STOP。当前仍无确立原创主方法，先完成有限强参照准备再据独立控制决定核心假设，不无限增加已知baseline网格。所有旧STOP/原84值/PDF020/最终封存保持。
