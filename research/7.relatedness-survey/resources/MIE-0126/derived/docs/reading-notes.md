# MIE-0126 WaterTool 阅读过程（进行中）

2026-12-02T04:48:35.212946+08:00；Codex  (sqs_A100) <langxibielangle@qq.com>；固定114ef38dd…，v5有效序33。32前序Gate2关闭后才begin，当前未Gate2/关闭。原包133文件全清单留存；准备脚本漏JS/MJS，现从同一已核ZIP补82文本入口至106份，不执行源码。

## 已读部分与具体MobileIE关系

README全536行、MIT/包清单，以及reading-progress001列出的16个完整文本已静态读；export_mobile_onnx仅1–200、results-video仅1–118，其他核心路径仍待完成。不能把这份进度当完整项目分析。

MobileIE由mobile-nets.js登记为**评测候选**，不在methods/index.js的19个默认App方法列表；FGDPA则在App。导出器从MobileIE原仓库类MobileIELLENetS(12)和uieb_best_slim.pkl加载，作者未在本项目固定外部repo revision或checkpoint哈希。MobileIE的eval ONNX也不在当前133文件包内；不可宣称本次验证了权重或数值。此前Gate1已确定同一README内一般同场基准/依赖的范围边界，本次不因再读同一目录表自动扩成整个水下领域。

## 已核机制与信息边界（暂定，待调用路径继续核对）

- net.js先按长边256/32倍数把RGB转CHW，调用低分辨率网络；由局部协方差/方差、eps=2e-3及box平滑拟合每通道a,b，再上采样系数作用于原RGB。此为重新构造的增强pipeline，并非原MobileIE全分辨率逐帧输出。正尺寸JS舍入下1280x720变256x160；单份g的6个Float32系数面983040B（.9375MiB），非峰值内存、非新增模型参数，另有状态/临时/I/O/激活。
- Stabilizer参数EMA以1-exp(-dt/tau)，72bin色度/亮度直方图L1检测切换（距离最大2，注释有0..1简写）；参数离散项变更也重置。48长边粗格按输入变化门控，把稳定旧输出低频修正加回；无光流/显式物体运动补偿。不能把“只动低频”当无拖影/无细节损失的验证。
- 正常Processor视频路径使用过去参数/输出状态；每N帧重估可复用旧系数。keyframes.js的整片前后端点线性插值使用未来关键帧，且refineKeys分析两端差异再细分；不是零未来的在线方法。opts.g路径绕过参数EMA与输出deflicker，--keys比较会同时改变信息和稳定器，不只是减少网络频次。
- bench-video解码仓库5对320px GIF，默认只48帧；报告称全917需要另设--frames。每格重新估计，tau=.5/deflicker=.7，与App深度模型默认every4有别。Diverout/组合包含整片未来信息。E_t是同坐标相邻输出差与参考差的RGB绝对误差，没有光流；亮度闪烁是全图均亮差，不足以替代运动对齐时序指标。
- reference来自人工选增强/一致化、256色GIF，非原始自然动态干净真值；5段917关联帧也不是917独立视频样本。论文/技术效果不能由此一般化。按帧数加权各clip均值（含按T-1算的时间项再按T权重），不是等权每clip或严格全transition池化。
- video-report的相对min-max四项PSNR/SSIM/LPIPS/FID综合依参与方法集合；其中没有E_t/时延/能耗。MobileIE表值18.38/.612/.258/47.1和34ms为项目自报；34ms源network-only WASM而非完整手机视频。net-speed暖机2次、8次取排序第5值，报告俗称median；无硬件身份/温度/方差或本次复现。

## 尚需完成

剩余结果/模型文档、worker/App实时预览与离线导出、其他方法/核心依赖、适用导出和测试静态证据、许可/数据/权重链及关键截图都仍待阅读。暂不签Gate2、不给最终资源结论，不开始下一127；0研究执行/模型加载/推理训练/GPU/Gate3。
