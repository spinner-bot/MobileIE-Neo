# 真实相机噪声的已知紧凑视频参照准备

2026-12-02；Codex  (sqs_A100)。[先例86](../../5.prior-art-survey/docs/86-real-camera-noise-and-compact-video-reference.md)、[实际读取范围](process/source-reading001.json)。SDSD固定资料和零更新经典参照已经完整，并非等待旧任务；论文长期目标active未实现。

下一只核一个近期已发表强参照PocketDVDNet，不增加宽泛模型榜单：作者repo观察到main为46b6e9dfe17529dc8829011e756013a32ed34161，README blob6bd465aa15fe0e2aaa5decd2e489c03cb73054c2，声明GPL-3.0和多个权重版本。当前只读论文相关章节、README/目录/commit元数据，**尚未读完整模型/loader/window实现或取权重，未执行网络/安装依赖/GPU**，也尚未登记新科学协议。

接续动作：用固定commit读取最小模型、checkpoint loader、窗口/padding/tile及v1.0权重身份；检查是否能只用自有已有PyTorch环境，不执行bootstrap/uv sync或借其它环境。如可行，再独立登记有限已知参照的推理资格和增强前/后、真实五帧/同帧复制控制，不先改模型、训练或宣告原创。中心五帧及其未来/等待必须由实际代码核定，不将消费GPU或Apple M3成绩称手机实时。

F0原始展开训练R41早已核过并被当前权重继承，不重新当未试新方向；C1/所有旧STOP保持，不扩失败候选外部救分。真实噪声模型、压缩/KD和去噪前后顺序都已有先例，强参照准备不能替代原创主方法。原84值/PDF020/独立最终/7号与其它worktree保持。
