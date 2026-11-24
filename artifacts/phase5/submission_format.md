# 官方提交格式验证

结果 **已通过离线校验**。源格式来自 Kaggle 原始数据压缩包中的 `sample_submission.csv`。本地样例和元数据均与压缩包成员逐字节相同。赛后主办方论文确认任务按数据集划分测试图像并以 ARI 评估，对簇标签做一一重命名保持 ARI 不变。 [Kaggle 数据页](https://www.kaggle.com/competitions/animal-clef-2026/data) · [主办方论文](https://ceur-ws.org/Vol-4283/paper316.pdf)

| 检查 | 结果 |
|---|---|
| 列和顺序 | `image_id,cluster` |
| 数据类型 | `image_id` 是非负十进制整数，`cluster` 是字符串 |
| 簇标签 | 匹配样例的 `cluster_<dataset>_<非负整数>`，同簇共用标签 |
| 覆盖和顺序 | 精确覆盖样例的 2,409 个唯一测试 ID，并保留样例行序 |
| 编码 | UTF-8、LF、无 BOM 的逗号分隔 CSV，与样例相符 |
| 额外元数据 | 样例无额外列。训练身份和 `identity_source` 留在源文件 |
| 簇划分 | 对整份文件验证了双向一一映射，转换没有合并或拆分原簇 |

Phase 4 原始 CSV 含 4 个内部诊断列。生成的两列文件保存在独立的本地 `submission/submission.csv`，按每个簇最小的官方图像 ID 确定簇编号，输入行顺序不会影响结果。编号属于输出命名，图库身份不写入提交文件。

- 样例 SHA-256 `129c4c160049bac1b14c2cf71067d86d859de72ffa16c9db37dbd5a44a60da8b`
- 原始预测 SHA-256 `7b0e1b333e176274be5d1f977ebb87b653b2f145fa5ca7fadb25d27671de5070`
- 提交版 SHA-256 `a3f0883c75de3595f9afa61d55f7734ef072e5882635a58c6a170b61b91774fa`

Kaggle 服务端接受状态 **尚无法验证**。本阶段没有上传竞赛或课程平台。本地转码与离线验证入口为 `scripts/phase5_submission.py`。
