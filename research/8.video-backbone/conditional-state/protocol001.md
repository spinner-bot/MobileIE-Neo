# CF1：先条件特征可学性，后有限任务检验

2026-12-02；Codex  (sqs_A100)。首次CF1前向/新采样/更新前登记；candidate001三项准入已明确，但新颖性、有效性及手机价值未建立。只做下列有限预实验，不打开DEV/最终/新SDSD来源，不重开旧STOP。

**固定模型。** 原F0两seed、冻结2232参数的head.block1编码器；R采用R43存档head RMS，仅单位。G为36通道DW3/PReLU36→PW24/PReLU24→PW24，1908参数；δm末层0，v=softplus(logit)+1e−4且bias使初始v=1。原生三帧feature按旧→新堆叠，缺帧重复首帧。矩readout在首FSTS加aR²v并以原bias−aR²初始化；point不加v/不改bias。G与其余decoder可训练，总5983/联合活动3751，未来0、无flow/MC。独立current/temporal G预训，随后各复制成point/moment四模型，不混用或选best。

**人工资格。** CUDA不可见/CPU2+interop1、FP32确定性；原F0 seed0、B1T4/32×40/seed2805的人工RGB与已定义合成暗化标签。初始point/moment的current/temporal输出对F0差≤2e−5；v有限且≥floor。正确构造SYN标签，ND监督mask不得创建该标签；初始G的上游因零末层可无梯度，两个current/temporal G各3次丢弃Adam1e−3 NLL更新后所有活动梯度有限、最后一步上游非零。记录初末NLL/MSE及均值响应，响应非零只作接口检查不作质量结论；全状态丢弃。小扰动末层后真历史梯度>0、同帧他帧梯度0、流式/批与reset≤2e−5、未来前缀不变；只这个形状/扰动，不扩bit/优化器回放。

**预训练预算与早停。** 资格后一个CPU2/OpenCV1/nice5数值worker（当前GPU全忙，不申请GPU），可用RAM≥8GiB/自有缓存剩余≥2GiB。完全重用Pool8：57SYN/12ND train池，B1T8/128；预阶段只取sampling_seed1991、data_step34000+2s，s=0..255共256SYN批，两个F0起点也共用批。每seed仅两个独立G（current/temporal）各256，fresh Adam1e−3/(.9,.999)/eps1e−8/wd0/globalclip1，无LR曲线/teacher/额外loss。编码器固定，最小化逐latent坐标mean .5[(Z*−m)²/v+log(v)]。总1024 G优化更新/8192 G样本帧，观测编码4096/标签编码4096帧，只保存唯一256最终，不挑best/长度。

固定可学性check为sampling_seed1990、data_step38000,38002,38004,38006四SYN T8窗，两个模型起点共享。只读同观测/标签：每个seed的两个G分别相对baseline m=Z_current,v=1，要求**组NLL更低且标签MSE比≤.95**，四个完整比较全部通过才允许下阶段；记录每窗所有数值/uncertainty标准化残差，不将其当独立统计置信度/完整校准。固定256后若任何失败，保留预训最终/全部check，停止本1908head/原生三帧/单位/监督/预算/初始化/LR及追加seed/teacher/长度的局部补救，**不运行联合任务阶段或扩大DEV/成本**。这仅否定此配置/投资，不否定全部后验模型或真信息存在。

**联合任务阶段（仅全4可学性通过）。** 复制current G为spatial_point/spatial_moment、temporal G为temporal_point/temporal_moment，各自原F0 decoder初始化，均保持相同初始功能（pre头带来变化是预训后状态，不再声称恒F0）。每臂每seed512共同MixedPool步骤sampling_seed1991/data_step36000..36511，偶SYN/奇ND、T8/128。loss=raw RGB MSE + .001×SYN latent NLL；ND无latent clean标签/NLL=0。G lr1e−3、decoder lr1e−5，其余Adam/clip同前；encoder一直冻结，moment bias/点模型明确，fresh optimizer不继承预训moments。无新loss/数据比例/温度网格。合4096联合更新/32768学生帧；两阶段总5120更新/40960 G样本帧（编码器共享，不能称相同总训练FLOPs）。唯一512最终，不按墙钟截断/改budget，非有限停止保留，不科学自动重试。

**完整任务评价（仅联合完成）。** sampling_seed1990/data_step39000..39015，16 T8训练场景窗，8SYN/8ND draw，两F0起点复用同输入/GT。14臂：F0/F0_FB/F0_DIS；spatial_point及其FB/DIS；spatial_moment及其FB/DIS；temporal_point/其同权重current；temporal_moment/其同权重current/其同权重zero-v读出。原.5递归、各空间底座自己的field、共同GT估计指标场、所有帧/来源/PSNR120封顶与空mask记录，不筛场景或挑seed。共448序列/3584逐帧/56均值；256共享观测encoder图、2048 decoder图、1536 G图（zero-v复用真m/v，仅额外decode）、1344部署双向对/112参考估计双向对；SYN固定标签encoder另128图。原输入/预测/标签语义、全部逐帧/来源和实际不同scene数保留，非独立DEV/自然动态或最终。

必要门四域seed逐一：(1)spatial_point/spatial_moment/temporal_point_current/temporal_moment_current各对F0，均值PSNR≥−.10、最差窗≥−.75，共16；(2)temporal_moment对独立spatial_moment及同权重current，均值PSNR≥−.05/最差≥−.50、E比≤.95，共8；(3)对temporal_point及自己zero-v，质量同(2)、E比≤.98，共8；(4)对F0/spatial_point/spatial_moment各自FB/DIS，质量同(2)、E比≤.90，共24。56门全部必要，失败就按原固定模型/目标/权重/步数/学习率/seed止损，不进正式训练/外部/手机；全过也只是有限投资信号，创新与完整成本仍未成立。

**运行与费用。** 总5983/活动3751，解析卷积5592HW+144/1080p11.596G，两个12通道FP32原生过去feature共199065600B；当前36通道打包、m/v和原F0工作区另计，不能称约4K/零开销/峰值或手机速度。只用自有现成环境及data，不借他人GPU/目录；CPU共享保护，不以墙钟截断算法预算。真实过程/异常/结果分别留档，小步提交与阶段推送。

预阶段若失败，只绘全部四check的MSE/NLL点图及四固定SYN末帧的feature目标/观测/预测m和v（RGB表示不适用，不造增强图），实际阅PNG，报告不假造联合评价；若全任务完成则四固定图：56均值、56门、完整历史/矩/强post配对、首SYN/ND末帧×两seed14输出联系表。原84/snapshot003/PDF020/封存最终/7号和其他worktree与全部旧STOP保持，论文长期goal active未完成。
