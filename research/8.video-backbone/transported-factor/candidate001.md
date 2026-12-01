# TF1：将可传输自由状态作为乘法系数，而非特征偏移

2026-12-02；Codex  (sqs_A100)。当前是有限投资假设，没有建立原创性、视频收益或手机价值。CF1/DN1与全部旧STOP保持。

**先纠正历史。** R63当时没有训练，但其同一结构后来在R64完成24000更新与完整质量评价，因此不能以“R63未训练”为由重开。R64是quarter8的project与warp历史的凸组合；L1是无显式空间传输的quarter32自由ConvGRU。两者都有明确失败范围。TF1不恢复其源码/权重/预算或扫描宽度：采用有独立已知GRU控制含义的8通道可传输自由状态，并将其输出进入原首FSTS的一个因子；以同一状态核心、另一读出函数做完全匹配的独立对照。

原首FSTS为a*z²+b，a=w1*w2。令δ=R*upsample(readout(h))，R仅旧R43单位，则：

```text
square: (w1*(z+δ))*(w2*(z+δ))+b = a*z² + 2a*zδ + a*δ² + b
factor: (w1*z)*(w2*(z+2δ))+b   = a*z² + 2a*zδ + b
square - factor = a*δ²
```

readout末层初始0，两者初始函数和对δ的一阶响应一致。新问题是：在需要学习运动和自由记忆时，去掉修正项的自平方是否能保住空间恢复并促进真正历史利用。上述是已知代数，与旧R3 cross/mean解释直接相关，不是新理论。即使head在固定z下对δ仿射，整个decoder仍非线性；δ也由当前/历史共同决定，不声称独立噪声、无偏/校准后验或全网方差保证。a可负，不能断言删除项一定去噪或更亮。

**状态。** 原F0全部权重/eval起点保留，encoder可训练；取平方前z/R，avgpool4，再Conv1 12→8和tanh得到p。当前p/上一h经DW3(16)/PW8/PReLU8/Conv2预测±2个quarter像素偏移；复用已知连续双线性gather，越界回退p。reset/update由cat(p,warp(h))的PW16产生；candidate由cat(p,reset*warp(h))经DW3/PReLU16/PW8/tanh产生；h'=(1−update)*warp(h)+update*candidate。它可生成新状态，不限于R64的原观测凸平均；与普通GRU/空间传输也无新原理声明。首次历史=p，同帧控制每帧历史=p，仍运行同一field/cell。没有F0输出伪教师、GT flow部署、latent NLL或额外噪声图。

状态因tanh/凸更新/双线性回退逐元素保持[-1,1]，不等于循环Jacobian收缩或无限长度稳定保证。仅持久8×ceil(H/4)×ceil(W/4) FP32，1080p4147200B；模型/当前激活/warp等工作区另计。总5193参数，卷积MAC原3828HW+144再加1008*ceil(H/4)*ceil(W/4)，1080p约8.068G；pool/warp/elementwise/访存未计，不能称免费或手机速度。

**最少独立控制。** square_spatial/square_causal/factor_spatial/factor_causal四模型同参数/共同初始化/训练预算；各自当前替代、真实历史、零位移干预。factor另有同z/h/δ的square读出干预，不把其函数破坏当机制成功；独立训练square控制必须同时过。F0、两种独立空间模型各自FB/DIS保留，不能只打赢自己raw。R3/ABM/MI-RNN/GRU-VD/STGRU/R64/L1等先例边界见note91；普通组件组合不直接构成论文贡献，只有完整门与后续成本/外部/新颖性进一步通过才值得正式研究。
