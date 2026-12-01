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


## 2026-12-02T04:52:08.247303+08:00｜第二段阅读：结果全篇、worker／核心与App1–738

已完成完整results-video419行/results92行/diverout-model、export_mobile459行/worker347行/core442行/perceptual/player-gl/FGDPA-blend-Diverout和gpu-ref；累计28完整文件，另App连续1–738行。三张提供的PNG实际查看：手机/桌面分割与照片比较UI，不能验证时间稳定/真实手机耗时/数值复现。其余App739–2396及其他适用依赖仍待完成，未签Gate2。

### 来源报告与本次静态核对分离

- MobileIE详细表33.7ms对应256x160；同表1280x704为1019ms，两者均本机WASM单线程网络时间，不是目标手机全链路。视频报告18.38/.612/.258/47.1、E_t10.57/亮度.41已带公共稳定器；没有在合成off/on表单独给MobileIE，不能从FGDPA80%或其他方法改善百分数推MobileIE已证收益。
- README“怎么选”的旧序号/最快描述与后续新增表不完全同步；以明确实验表/条件分别叙述，不跨历史段选最好值。35方法质量排序含不同训练集/后处理、UVENet前后5帧、DM-UW未来关键帧和时间wrapper，不能做公平轻/重模型优越性结论。UnDIVE可能训练重叠/AquaFastNet用EUVP测试挑checkpoint等仅为本项目自述，不等于本次审计过原始数据链。
- 拟合局部系数/整片关键帧相对逐帧的PSNR/SSIM变化来自旧240帧子集；不能与917主表拼接。合成40帧已知平移的warp与自然GIF E_t不同，指标不互换。组合和Diverout在曝光抖动下亮度及warp反而更差（表原值保留），反证“加平滑总会减少闪烁”。
- perceptual实际为AlexNet线性加权距离及Inception2048协方差FID，sqrtm仅非finite时加1e-6并取实部；无本次权重/数值认证。脚本会跳过缺失方法clip文件但参考特征仍含全部clip，未来核原始结果须逐方法核覆盖；不能据此断言发表表格已发生漏clip。917相关帧/5clip与非独立人工pseudo-reference也不支持独立泛化认证。
- 导出器为MobileIE/FGDPA裁0..1、ONNX17/动态空间轴、静态代码给若干测试尺寸逐像素diff打印；只是核到检测逻辑存在，未运行。外部repo/checkpoint未固定哈希，models/eval产物不在包，不能把作者报告<2e-6当本次验证。

### 实时显示与因果信息路径

worker串行维护preview/export分开的Processor状态，GPU错误时释放并退WASM；GPU指纹只在固定一张测试图上48均值/阈值.01检查，缺ref返回true，MobileIE候选不在App默认Methods/ref中。这是有限健全性检查，不是各算子/设备正确性的全面证明。运行时14.2/26.8MB等资源还远大于20KB模型文件，完整部署成本须另量。

App已读调用路径说明：普通播放在worker低图重算/拟合，GL每帧对当前视频套系数；worker拟合系数又做.6更新，App再以120–1500ms ramp过渡。显示维持原视频FPS与增强估计更新率分开，存在历史系数滞后和空间未对齐风险，不能称每帧都跑网络。GPU系数纹理RGBA16F、CPU系数Float32；不能未测就说逐像素完全等价。

Diverout/组合通过collectKeys先遍历整片（Mediabunny或video跳转），并可按两端差细化；普通低图更新则只用已得帧/状态，但App739后导出仍待核。Diverout文档为两段实拍/合成probe拟合的第三方黑箱近似，原研究probe脚本/素材未收录，不据其断言商业App内部必然无AI。所有结论仍为本资源过程性发现，最终审查/跨资源综合未开展。


## 2026-12-02T04:54:13.667175+08:00｜App2396行/编辑依赖全篇完成（累计30全文文件）

App后续739–2396已连续读完，lib/edit.js全读；确认为source新建/跳转/暂停/换方法都会重置preview状态，export有独立slot并在开始重置。Methods仍只默认19个，MobileIE仅评测注册。核心未来信息路径和展示FPS/网络更新分离由完整调用链支持，不再只依README。

- 快速buildColorizer先collectKeys全片估计，保留每个key的g；net是a/b系数、matrix是Diverout，post开启则另fit，blend双路各自插值。再对全部解码帧GL绘制/编码；这是先分析整片的离线流程。与常规逐帧export的参数EMA/deflicker不同。关键帧列表存储随片长增长，MP4 BufferTarget/fastStart in-memory又保留编码输出；不能仅以单份系数payload或小权重宣称固定低内存。
- 剪辑导出只解码保留段，先以足够裁切输出的全景尺寸调色、再旋转裁切，速度变化会跳过部分输出帧；参数fit/crop顺序可能改变质量，不能混表。非快速colorizer在跨保留段时未独立显式reset，仍由Processor差异检测/时间间隔处理；这里只识别需验证的边界，不声称已见错误或拖影。
- 普通exportVideo将样本实际timestamp/dt传入Processor，快速路径将第一帧时间减为0；后续协议需审查非零起始时间、长缺口和剪辑重连的状态定义，不能把所有视频假设为固定30FPS。App demo为24FPS，与bench合成/视频帧率各自保留。
- Node视频benchmark在预解码所有片后开始每方法计时，含逐帧拟合/应用与首次lazy session创建，但dump/指标和编解码不在该计时内；network-only net-speed另有暖机/重复口径。PRE模式只读已预算输出再拟合，其原UVENet推理成本必须另记，不能跨两种计时相加/比较。
- 源码存在本地缓存、串行任务/重启、编码回退与OPFS拷贝等工程支出；没有在本调研设备或手机执行验证。截图数值/作者说明不补足真实性能、内存、驱动/热态或精确基准原始日志。剩余方法封装/许可和适用测试等仍待读，Gate2仍pending。


## 2026-12-02T04:58:21.862304+08:00｜全部方法封装/合成评测与三转换脚本读完（累计47文件）

已完整读剩余7传统方法、FUnIE/UIEB/WaterNet-UVE封装、synth、bench、info/help，以及export_extra/export_uieb/quantize。分类为本项目重实现/适配：Sea-thru用ULAP相对深度、UDCP默认WB及0.1%背景平均、IBLA替换滤波，MLLE用闭式/逐像素局部统计；不能把它们都当原作者原设置的受控结果。UI/info中FGDPA19.39/.612与917主表18.95/.619等旧数字并存，不选取最好片段冒称统一实验。

### 重要静态差异：合成组合分支没有文档所说的时间平滑

详见synthetic-blend-protocol-discrepancy004.json。固定bench.mjs给有关键帧g的稳定运行统一设video:null；blend的runBlend直接把opts.video传给深度sub Processor，因此其深度分支EMA/deflicker关闭。真实bench-video则专门保留blend的video。docs/results.md却称组合的深度分支照常平滑。只能认定固定脚本与文档/另一基准不一致；精确表的原执行commit/参数日志未知，不改数值、不声称重跑或作者实际未用别的版本。这也限制把合成组合负收益当成同一稳定器的单因素反证。

合成source为单画布整数水平平移、简化线性光散射/固定水质、均匀噪声与全局曝光抖动，真值是同画布平移裁块。没有独立物体运动/遮挡/真实传感器noise；warp用已知2px位移而非估计光流，不能混自然GIF同坐标E_t。

量化脚本实际为>=16元素Float32初始化器转FP16存储后加Cast回FLOAT、动态QUInt8卷积；“fp16版”不等于半精度全图计算。19内置权重只核容器/来源摘要，未解析/加载图或运行。MobileIE/FGDPA导出有权重only与strict=True；较旧WaterNet/UVE/UIEB脚本却有weights_only=False、外部源码exec或strict=False打印keys，不能一概称所有导出都已安全/严格一致验证。本阶段所有这些脚本仅作为文本，0执行/安装/模型/GPU/Gate3。

剩余部署、适用测试/其他转换与数据/许可链继续核查，当前Gate2仍pending；未begin127。


## 2026-12-02T05:02:35.386942+08:00｜部署/许可/三测试全文与数据原始来源（累计66项目文件）

所有31份项目JS已完整静态读；另已读部署CI/Pages/SW版本标记/服务/复制辅助、manifest/gitignore、项目和各附带许可全文及三个测试文件。锁文件仅作全部package记录结构化metadata核对，不声称安装/当前NPM真实性验证。此source CI只配置npm ci/test；本次没有执行测试，也没有用源码存在替代CI成功证据。

三个测试包含滤波暴力对照/色彩与金字塔/编辑/关键帧、部分合成场景/UDCP20帧闪烁、固定模型输出范围与有限性及48均值GPU指纹；没有MobileIE候选专门的自然视频无时序对照、手机稳态/能耗、或合成blend的video配置断言。图像范围/score表同步断言不足以认证科学比较公平。

附带MIT/Apache2/MPL2文本及各权重声明留存，ORT仅短版权/链接标签；不把根MIT外推到EUVP/UVE图像或未散布eval权重，不作法律有效性/合规认证。Pages排除models/eval，固定包确无MobileIE eval模型；部署资产hash版与独立模型缓存可帮助工程复现，但不能补足原执行权重/表格日志。

另核原始TrentQiQ/UVE-38K公开托管的截止前2022提交：完整12树项包含10张raw/refGIF（5对），README5049B与Gitblob逐字节匹配。primary明确GIF只是视频小片段，完整数据50序列/>38000帧、来源Dive+/URPC；每帧先由12方法生成候选，志愿者按整段表现选方法，风格不一致处再后精修，其中含WaterNet/RGHS/Fusion。故参考生成方法与部分参评基线有关系，但不据此断言训练泄漏。WaterTool的917帧/320px及palette只是其报告，未下载/解码GIF或全量视频独立核验。

原README附TCSVT2021和SGUIE2022引用，不能照收WaterTool的MTA2023数据文献归属。固定树无LICENSE文件/API license:null/正文无明确图像使用授权，权利状态未知，不从公开链接推断可任意复用。只读metadata/README，没有访问云盘、注册/发信或下载图像；接口不支持/readme的400原样留存，改固定contents成功。该数据为本项目已有泛依赖语境，不新增独立MobileIE方法或被引身份，不改变Gate1目录134。

当前仍有适用转换/工具需核，未签Gate2/未begin127，0研究执行/模型/GPU/Gate3。


## 2026-12-02T05:06:52.365576+08:00｜转换、量化与预览计量工具继续核对（累计81文件）

export_restoration522行、UVENet/LPIPS下载转换、8个量化/计量/转储辅助、CLI及两预览probe已全文静态读。锁文件重新实数为25条package记录（含root），原进度文字26已更正，原文件不改。

adapter-concordance-review009逐项绑定源码：MoCE ref和导出版构造前已全局去路由噪声，导出还把topk1稀疏执行改为四专家全算再加权；即便确定性数值近似，也不证明原随机推理分布等价或原稀疏执行成本。ICELUT Ref无TRILINEAR_EXT时直接调用同一个Net，只有外部扩展配置时才是C++独立对照；原验证命令/日志未获，不能据脚本存在认证“已与原C++比较”。

UVENet原生PyTorch为当前±2格窗口、头尾复制后写uint8，common net-speed不含PRECOMPUTED且原生脚本无计时输出；其表格7833.1ms来源需另证，不一概纳入WASM口径。转储分数使用uint8，原浮点质量分与dump补算值不能无条件等同。量化仅15离散帧/一段40连续帧；GPU指纹单图48均值，均为有限检查而非完整正确性/时间泛化认证。

CLI Diverout完整解码两遍（先估计全片key再渲染）、名义平均fps/H264/audio-copy，无App refineKeys；与App不是同一在线低延迟管线。preview-accuracy在160x90捕获后做同尺寸静态参考，preview-flicker在固定画面看64x36均色probe，可加软件CPU节流/延迟；都非真实手机/自然运动参考验证。另sheet-real仍对所有METHODS直接m.apply而blend无该函数，不能默认全部工具与当前注册表相容；仅静态识别，没运行报错或修外部源码。

剩余浏览器辅助/外围HTML-CSS仍待，未Gate2/未begin127，0研究执行/模型/GPU/Gate3。


## 2026-12-02T05:12:31.244799+08:00｜适用103文本全部补读与133文件覆盖核验

本段完整补读22文件：index.html、package-lock.json、style.css、icons/icon.svg、scripts/batch-check.mjs、scripts/e2e.mjs、scripts/edit-check.mjs、scripts/export-identity-check.mjs、scripts/export-methods.mjs、scripts/export-speed.mjs、scripts/fast-export-check.mjs、scripts/first-frames-check.mjs、scripts/ios-fallback-check.mjs、scripts/local-copy-check.mjs、scripts/mobile-keys-check.mjs、scripts/recover-check.mjs、scripts/reexport-check.mjs、scripts/smoke.mjs、scripts/split-sync-check.mjs、scripts/stress-ui.mjs、scripts/sw-check.mjs、scripts/webgpu-check.mjs。与010合计103份适用项目文本全文静态读完；大文件分段读取，先前输出截断部分重新补读，不以准备/列名代替阅读。三份通用压缩依赖仅做完整性、版本/许可声明核对，未逐行科学实现审查。133文件原始ZIP重新全CRC及每成员字节/SHA核对通过；覆盖矩阵012区分103文本、3依赖、19ONNX、2WASM、3已实际查看截图和3外围媒体。

export-identity-check只抽15/45/75三个帧、320×180、每帧新Processor的静态方法参考，以PSNR矩阵选最接近方法；不能认证整段时序/正确原权重。fast-export-check默认7传统方法、固定0.5s key、640/320低图；若给UVE只取每clip前48帧且无App自适应细化，不与917主表或完整App等同。export-speed的计时从点击到下载事件，排除随后saveAs/ffprobe，与网络单次计时口径不同；720p注释与实际默认1080不一致，设备仍桌面Chromium。

ios/mobile/local-copy/reexport/recover/batch脚本主要通过桌面Chromium monkey-patch VideoDecoder、隐藏video、blob.stream等故障；验证目标含重试/OPFS副本/关闭读源/换片状态/取消恢复，但本次未执行，也不是iOS/Android真机验证。split-sync用160×90局部梯度相关代理（注释Sobel，实际中心差绝对和），只在左相关≥.7时记右最低；两半都错位可跳过，不能证明逐帧精确同步。webgpu-check明确SwiftShader软件Vulkan、单合成图/最大差≤2，且回退WASM可通过：不能当原生硬件GPU性能/全部模型等价证据。

first-frames-check人为调暗/变色前4帧、前2秒全局RGB均值最大差阈值6；不涵盖局部鬼影/物体运动，且“应完全相同”的理想描述未剥离重新有损编码差异。edit-check按预设640×360/30fps/特定片长检查剪辑，不是任意VFR/非零起始PTS/高分辨率完整证明。stress-ui主要以stuck控制退出，记录errors但没有以其单独判失败；其存在/CI配置均不等于成功日志。sheet-real直接对所有METHODS调用m.apply，但blend只给estimate且无apply，存在静态接口不相容；未执行报错。进一步交叉核对blend.js与smoke：blend明确needsModel:true，smoke会跳过这些条目，因此不能把sheet-real的blend接口问题推广给smoke。

index说明参数τ=.6/输出deflicker=.6、默认fast每.5s及1080p/HEVC；与评测τ=.5/.7/every1分开。HTML静态文案16法，动态当前METHODS19，简单模式前6；外观/方法列表变化不代表模型科学比较。样式/图标/锁文件全部读为外围配置，锁内25记录(root+24)，不从hash声明认证远端当前NPM/实际安装。当前仅完成阅读与覆盖，结论和独立阶段Gate2仍待；未开始127，0外部代码/模型/实验/GPU/Gate3。

源码交叉核对更正：首次本段草记把sheet-real风险也写到smoke，复查blend.js的needsModel:true和smoke跳过条件后已撤去该判断；固定原件不改，也未运行任一辅助。
