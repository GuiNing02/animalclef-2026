# 固定融合基线

这组实验评价固定全局与局部融合在已登记及未登记个体上的表现。各物种的图和阈值在 Calib 上选择，Holdout 分数只在查询照片上计算。它与最终 Confirm 使用不同的划分。

## 基线方案

| 物种 | 基线配置 |
|---|---|
| 猞猁 | DINOv2 0.50 + ALIKED raw 0.50，Average 0.55，通用 Top-5 |
| 蝾螈 | DINOv2 0.25 + ALIKED spots 0.75，Chinese Whispers 0.80，通用 Top-5、跨视角 Top-2 |
| 海龟 | DINOv2 0.50 + ALIKED raw 0.25 + DISK raw 0.25，Average 0.70，通用 Top-5 |
| 角蜥 | ALIKED raw 1024 + LightGlue + Partial Affine，Average 0.55 |

## Holdout 结果

| 物种 | Mixed ARI | Known / Unknown ARI | AMI | Precision | Recall | False Merge | False Split |
|---|---:|---|---:|---:|---:|---:|---:|
| SalamanderID2025 | 0.5006 | 0.4720 / 0.5155 | 0.5719 | 0.9744 | 0.3393 | 1 | 74 |
| SeaTurtleID2022 | 0.2383 | 0.2117 / 0.2532 | 0.3328 | 0.9452 | 0.1380 | 4 | 431 |
| LynxID2025 | 0.1190 | 0.2084 / 0.0607 | 0.1748 | 0.2202 | 0.0988 | 85 | 219 |

蝾螈在这组实验中取得最高的 Mixed ARI。海龟误拆分多于误合并，低召回表明不少同身份照片仍被分到了不同簇。猞猁的 Unknown ARI 低于 Known ARI。

## 官方查询的基线分组

| 物种 | Query | 预测簇 | Gallery 锚定 | 单例 | 最大簇 |
|---|---:|---:|---:|---:|---:|
| LynxID2025 | 946 | 316 | 78 | 81 | 14 |
| SalamanderID2025 | 689 | 643 | 145 | 609 | 4 |
| SeaTurtleID2022 | 500 | 360 | 1 | 252 | 4 |
| TexasHornedLizards | 274 | 216 | 0 | 180 | 7 |

这些统计描述模型输出。角蜥和其他物种的官方查询均缺少公开身份真值，单例数量不能直接解释为错误。蝾螈的部分中间簇含多个图库身份，最终按各查询的最高簇内参考分数锚定。见[图库关联审计](gallery_audit.md)。
