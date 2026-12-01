# 资格执行修订002：已核查NumPy标量

2026-12-02；Codex  (sqs_A100)。资格001在weights_only读取时自然失败，0模型forward/0真实像素；完整config/runtime/failure保留。静态get_unsafe_globals及pickletools只读data.pkl显示原checkpoint末尾best_psnr使用numpy._core.multiarray.scalar、numpy.dtype('f8')，并包含优化器/调度器metadata。非模型结构或科学效果失败。

唯一加载改动：先确保静态非默认globals恰为上述两个，再在局部safe_globals上下文允许NumPy scalar、dtype和对应Float64DType；继续weights_only=True，所有模型state tensor strict不变。不注册其他任意类，不调用原weights_only=False loader；记录checkpoint顶层键/模型tensor数及best_psnr类型但不按其值选模型。若还有未核查对象则再次停止审查。

重新冻结adapter/qualification/IO及本修订、原协议、来源/权重metadata，运行输出qualification002；原资格001和freeze001不改。全部人工输入、容差、尺寸、32中心/128实际网络调用和科学边界原样；不把加载错误计作方法失败，也不把修复称为科研贡献。
