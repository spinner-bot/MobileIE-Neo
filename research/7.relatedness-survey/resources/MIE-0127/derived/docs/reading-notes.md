# MIE-0127 AWB-Framework 阅读过程

2026-12-02T05:24:04.379617+08:00；Codex  (sqs_A100) <langxibielangle@qq.com>；有效v5序34，33前序关闭后才begin。固定8f3d1307d974bad7c924edd3ba608b1cdc7741bb；24文件全部为文本，全部全文静态读（包含一个0字节init）；ZIP36562B/CRC/24SHA核通过。无论文、权重、运行表、图像或数据原件，不能声称视觉/数值复现。

## MobileIE具体关联与信息契约

模型复用FST/MBR/HDPA式通道和空间门控，head输入3通道；改尾部MaxPool8、MBR12→64/ReLU/Dropout.5/1x1到3/ReLU，再空间sum和L2 normalize为[B,3]照明方向。训练只用img/label的角度误差，img_gt被解包但不入loss；不是输出增强视频/逐像素恢复，正常forward无过去/未来/状态。forward_warm独立使用DropBlock且绕attention，Trainer未调用，不把未用的ColorUniformity/MultiScale/awb/maskedmean算进实际路径。

## 静态一致性和可运行边界

slim仍构造MobileIEISPNetS：头4通道、尾PixelShuffle图像输出；来源模型头3通道且角度向量尾。默认融合head应[C,3,5,5]而目标[C,4,5,5]，load_state_dict不做尺寸适配；tail也未对应，故不能视为AWB可用重参数化导出。仅符号shape核，不运行。MBR用BN running stats折叠只在eval条件有对应意义，未附equivalence/timing测试。手算默认12/rep4可训练参数228055（不含BNbuffers），非原MobileIE4075，非部署成本。FST/FSTS仍两个标量同x1相乘加bias，普通forward不存在time-state。

registry导入dataset会执行其init中不存在的gehler_dataset/nus8_dataset（24文件无这些模块），是固定包内启动阻断。opt_format用os.mkdir且experiments父目录未随包；训练保存读args.save_dir而parser只设save_model_dir；--task test读config[test][save]但默认YAML无test。pretrained定义bool却传torch.load当路径、type/type-warm参数未接入Trainer；这些是静态契约问题，不曾运行报错。EarlyStopping best_weights=state_dict().copy是浅拷贝，不能保存在后续更新中独立不变的tensor快照；磁盘best另存和min_delta早停目标还可能不一致。Evaluator接loss tensor不item/cpu，CUDA到NumPy存在边界；test_bz>1则batchmean作一条error，不等逐图percentile。“AVERAGE ACROSS FOLDS”仅打印，没遍历所有fold/相机。

## 数据与公平性

NUS默认exclude SonyA57：其它七相机文件夹所有txt训练、目标相机所有txt验证；单相机列表fold1–3，但注释0–2不一致。all字符串与exclude走同一分支，没有真正特殊all含义；txt未去重/验重叠，原目录未附，不判实际泄漏。ColorChecker直接MAT fold索引（yaml0、文字1–3分开），gt按原metadata；Cube编号≤1000训练/>1000测试，色卡/蜘蛛mask函数定义而未实际调用，GT缺行时只跳标签未同步删文件可能错位。

NUS/ColorChecker读预处理npy、BGR→RGB、逐图max归一/色卡mask/按illum除色校正，最后输入与派生GT都gamma1/2.2；illum监督仍方向。Cube黑位2048/white14582处理，非统一相机ISP。增强随机crop/±30°旋转/flip、input通道scale.6–1.4，GT不乘色scale而label同scale（与文案同时img/GT缩放不符）；当前loss不用img_gt，不能把这一文案差异直接判训练监督错误。所有为独立照片与单光假设，无视频场景ID/真实动态GT。官方三个dataset网页作为本项来源/许可/划分核查，不因泛依赖扩为新的MobileIE资源。

## 许可、环境和待办

固定24树无LICENSE/NOTICE/权利声明、无checkpoint/results；公开托管不自动许可再分发或性能认证。environment.yml全文读：Python3.8/Torch1.12.1+cu113及大量混合依赖、原他人prefix仅作为源文本保存，不使用该路径/安装/环境。README说environment.yaml而实际.yml、注册示例models/create_dataloaders不同于实际model/build_dataloaders，不把示例当已验证命令。dataset来源primary页继续只读获取/保留失败，不下载图片。当前无Gate2，33旧closures/134目录保持；0外部源码执行/模型/训练/GPU/Gate3，下一128未begin。
