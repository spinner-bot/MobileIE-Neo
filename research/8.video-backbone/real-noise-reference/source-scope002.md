# PocketDVDNet固定推理源码与论文权重

2026-12-02；Codex  (sqs_A100)。先于引入源码/读取权重登记。固定作者commit46b6e9dfe17529dc8829011e756013a32ed34161，不跟随main或v1.1更换；本次只接入已发表参照，不主张新模型或原论文成绩复现。

通过GitHub连接器已实际读models/pocketdvdnet.py、workflow/inference.py、recipe及下载学生配置。模型文件独立只依赖PyTorch和标准库；不通过导入models/__init__加载FastDVDNet/Shift-Net训练依赖。两个原Python文件原样保留，另保留完整GPL-3.0 LICENSE、README和原配置；不执行bootstrap、uv sync或安装整套作者环境。

作者推理是五帧中心输出：temp1三次三帧处理，再temp2处理三个中间输出。序列首尾反射索引；正常内部帧含两未来/两登记帧等待。原tiled函数补右/下到4倍数，再做四重叠象限并裁中心，最后clip[0,1]。因此每中心输出实际四次网络调用，不能写作一次dense调用、零未来或无额外成本；本项目不以whole-frame直接前向替代其tile路径。

固定checkpoints/pocketdvdnet.pt原Git blob f99839700ad8dd498f25f3c0530310e1ba20aff3、7839247B。仅普通公开固定raw URL取得一次，最多8MiB，完整大小和Git blob身份匹配后原子保存到zrh自有data/checkpoint缓存，另记本地SHA256。二进制不进Git；不下载教师/v1.1或据DEV选权重。没有官方独立签名/任务适配保证，Git身份只证明与该版本文件一致。

作者loader使用weights_only=False；本项目不改原loader源码，适配器以weights_only=True读纯权重字典，再复用原提取/键名映射并strict加载。若安全读取或strict匹配失败，保留失败、先查类型/来源，不自动改用任意pickle执行。源/权重准备不做前向、训练、SDSD评价或GPU；首次推理资格与科学比较另登记。
