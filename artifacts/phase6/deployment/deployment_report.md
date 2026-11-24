# Phase 6 MegaDescriptor 部署验证

两版官方权重均通过固定 revision、长度和 SHA-256 验证。本地 timm 使用对应 Swin 主干、全局平均池化和空分类头。采用 `torch.load(weights_only=True)` 读取已核对的 ZIP checkpoint，按 timm 官方规则重排旧版 Swin state，随后严格匹配全部模型参数。模型以 FP32 eval 和 inference_mode 运行，关闭融合注意力。

RGB 输入方形 resize，T-224 为 224×224，L-384 为 384×384，PIL 双线性插值，三个通道的均值和标准差均为 0.5。T 模型卡的短边 resize 示例需要固定形状才能处理本任务非方形照片，本次明确使用方形 resize。权重许可取模型卡中的 CC BY-NC 4.0，源码、许可和数据重叠分析见 [来源审查](source_review.md)。

| 模型 | 单图维度 | 单图 FP32 中位耗时 | 单图峰值 | 批次 / 中位耗时 | 全量分片最长耗时 / 峰值 |
|---|---:|---:|---:|---:|---:|
| Mega-T | 768 | 11.88 ms | 133.18 MiB | 32 / 93.56 ms | 19.06 s / 594.39 MiB |
| Mega-L | 1536 | 57.45 ms | 891.89 MiB | 8 / 430.58 ms | 152.60 s / 1756.38 MiB |

单图与批次耗时含 CUDA 同步后的前向，预热一次后测 5 次。全量用 5 张 TITAN X Pascal（sm_61）处理各 13,074 张官方有标签训练图。原始向量、L2 向量、行映射和分片均已写入独立缓存，并核对逐文件哈希。本次运行及缓存没有官方无标签测试图。

运行环境为 Python 3.10.4、PyTorch 2.5.1+cu121、Torchvision 0.20.1+cu121、timm 1.0.31 和 NumPy 1.26.4。FP32 输出均为有限非零特征。原环境未升级。

[T 运行清单](../features/T/manifest.json) · [L 运行清单](../features/L/manifest.json)
