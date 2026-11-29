# AnimalCLEF 2026 最终模型评估

基线提交 Kaggle 实际成绩为 Private 0.39656、Public 0.35700。0.55 是后续研发目标。

## 数据与规则

沿用 全局表征实验 seed 61423。基准比较使用相同的 Fit/Calib 抽样图像与原有 Gallery/Query 角色。
通过身份、SHA-256 和 200 对已知近重复候选的隔离检查。候选构造仅能看到 Query 姿态、全局向量和 Gallery 身份。Top-5/20/50 是每张 Query 的邻居上限。固定的 Gallery 与蝾螈跨视角候选另计。合并双向重复图对后，各排名器的唯一边数可以不同。

基线提交 历史回放使用原参数，参数可能曾见过新划分的身份。正式对照用新 Fit 重拟合。
Calib 和历史 基线提交 Holdout 的指标分别解释。拟合单特征概率时，Logistic 的斜率若非正，改为单调 Isotonic。局部特征只在候选分支存在，匹配失败与未计算分别编码。

ImageCLEF 列出 MegaDescriptor 为主办方提供的预训练模型。固定模型卡标记 CC BY-NC 4.0，本轮限非商业课程用途。Kaggle Rules 页未返回可读正文。海龟的 SeaTurtleIDHeads 与 SeaTurtleID2022 有来源重叠风险，缺少逐图预训练清单，Mega 路线结果不能用于证明无重叠泛化。
本轮保留无 Mega 海龟对照。 [ImageCLEF 官方说明](https://www.imageclef.org/AnimalCLEF2026) · [Kaggle Rules](https://www.kaggle.com/competitions/animal-clef-2026/rules) · [Mega-L 模型卡](https://huggingface.co/BVRA/MegaDescriptor-L-384/tree/33b3c6f4ee0c386a4126cc3dcd23843920613fa1)

## 局部匹配

| 分支 | 计划记录 | 复用匹配 | 已写入 / 计划新增 | 新提取描述子 | 状态 |
| --- | ---: | ---: | ---: | ---: | --- |
| LynxID2025/aliked | 10940 | 724 | 10216/10216 | 303 | 100% 经核验 |
| SalamanderID2025/aliked | 48818 | 1014 | 47804/47804 | 521 | 100% 经核验 |
| SalamanderID2025/disk | 48818 | 1014 | 47804/47804 | 521 | 100% 经核验 |
| SeaTurtleID2022/aliked | 116213 | 2260 | 113953/113953 | 2437 | 100% 经核验 |
| SeaTurtleID2022/disk | 116213 | 2260 | 113953/113953 | 2437 | 100% 经核验 |

完整性检查按候选图对和 keypoint cap 对齐，每个必需分支的记录须齐全。蝾螈全图对覆盖 265 张 Calib 图像的 34,980 个唯一图对，包含 Gallery–Gallery。全图对只作诊断，发布候选使用可控的 Top-K。

第一次启动的 worker 缺少原始数据路径配置，修正后继续同一候选计划。本次开发提取先查 身份识别基准 主缓存，有 715 条分支描述子可从 候选图消融 补充缓存复用却重新提取了。新运行和发布过程会校验签名后复用补充缓存。Calib 初次启动因校准变量覆盖图像变量退出，修复后由同一密封缓存重跑。

补算使用五张 TITAN X Pascal。匹配显存最高 159.11 MiB。本次补算流程用时 29.14 分钟。

## 相同 Calib 协议下的比较

### LynxID2025

Fit 524 张 / 55 个身份。Calib 79 张 / 11 个身份，70 张 Query，9 张 Gallery。

| 候选 | 唯一图对 | 真实正对覆盖 | 各分支原缓存→补齐 |
| --- | ---: | ---: | --- |
| blend_05 | 893 | 138/337 | aliked 43→893 |
| blend_20 | 1601 | 248/337 | aliked 73→1601 |
| blend_50 | 2687 | 334/337 | aliked 98→2687 |

| 原阈值对照 (blend Top-20) | ARI | AMI | Precision | Recall | 误合并 | 误拆分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_historical | 0.09435 | 0.18955 | 0.77273 | 0.05903 | 5 | 271 |
| baseline_historical_full | 0.39052 | 0.48397 | 0.57692 | 0.36458 | 77 | 183 |
| baseline_refit_sparse | 0.00000 | -0.00000 | — | 0.00000 | 0 | 288 |
| baseline_refit_calib_complete | 0.00000 | -0.00000 | — | 0.00000 | 0 | 288 |
| baseline_refit_full | 0.00000 | -0.00000 | — | 0.00000 | 0 | 288 |
| mega_l_raw | 0.19592 | 0.30292 | 0.23504 | 0.55903 | 524 | 127 |
| mega_l_monotonic | 0.00000 | -0.00000 | — | 0.00000 | 0 | 288 |
| dino_mega_l_raw | 0.16795 | 0.28699 | 0.22018 | 0.50000 | 510 | 144 |
| dino_mega_l_monotonic | 0.00000 | -0.00000 | — | 0.00000 | 0 | 288 |
| mega_l_ali | 0.03612 | 0.09498 | 1.00000 | 0.02083 | 0 | 282 |
| lgbm | 0.19080 | 0.33490 | 1.00000 | 0.11806 | 0 | 254 |
| multi_logistic | 0.18045 | 0.31868 | 1.00000 | 0.11111 | 0 | 256 |

| 候选和评分 | 策略 | 阈值 | Mixed ARI | Known ARI | Unknown ARI |
| --- | --- | ---: | ---: | ---: | ---: |
| blend_05 / baseline_refit_full | average | 0.05 | 0.30038 | 0.50954 | 0.24584 |
| blend_05 / mega_l_raw | independent_average | 0.65 | 0.24834 | 0.37011 | 0.22042 |
| blend_05 / mega_l_monotonic | chinese_whispers | 0.1 | 0.20464 | 0.37195 | 0.18220 |
| blend_05 / dino_mega_l_raw | independent_average | 0.75 | 0.26032 | 0.43556 | 0.22877 |
| blend_05 / dino_mega_l_monotonic | independent_average | 0.1 | 0.20306 | 0.29953 | 0.16236 |
| blend_05 / mega_l_ali | chinese_whispers | 0.05 | 0.34605 | 0.83589 | 0.26404 |
| blend_05 / lgbm | average | 0.1 | 0.31132 | 0.48809 | 0.17440 |
| blend_05 / multi_logistic | independent_average | 0.15 | 0.29915 | 0.51017 | 0.13577 |
| blend_20 / baseline_refit_full | chinese_whispers | 0.25 | 0.35252 | 0.47693 | 0.23288 |
| blend_20 / mega_l_raw | independent_average | 0.65 | 0.24834 | 0.37011 | 0.22042 |
| blend_20 / mega_l_monotonic | chinese_whispers | 0.1 | 0.20464 | 0.37195 | 0.18220 |
| blend_20 / dino_mega_l_raw | independent_average | 0.75 | 0.26032 | 0.43556 | 0.22877 |
| blend_20 / dino_mega_l_monotonic | independent_average | 0.1 | 0.20306 | 0.29953 | 0.16236 |
| blend_20 / mega_l_ali | chinese_whispers | 0.25 | 0.35252 | 0.47693 | 0.23288 |
| blend_20 / lgbm | average | 0.1 | 0.36323 | 0.52109 | 0.23517 |
| blend_20 / multi_logistic | average | 0.1 | 0.38146 | 0.51017 | 0.27117 |
| blend_50 / baseline_refit_full | average | 0.1 | 0.36523 | 0.46947 | 0.26411 |
| blend_50 / mega_l_raw | independent_average | 0.65 | 0.24834 | 0.37011 | 0.22042 |
| blend_50 / mega_l_monotonic | chinese_whispers | 0.1 | 0.20464 | 0.37195 | 0.18220 |
| blend_50 / dino_mega_l_raw | independent_average | 0.75 | 0.26032 | 0.43556 | 0.22877 |
| blend_50 / dino_mega_l_monotonic | independent_average | 0.1 | 0.20306 | 0.29953 | 0.16236 |
| blend_50 / mega_l_ali | average | 0.1 | 0.35789 | 0.46947 | 0.25155 |
| blend_50 / lgbm | average | 0.1 | 0.35425 | 0.49168 | 0.25380 |
| blend_50 / multi_logistic | average | 0.1 | 0.39568 | 0.51017 | 0.29431 |

Fit-only 基准 blend_50 / average / 0.1。选出 multi_logistic / blend_50 / average / 0.1。进入 Confirm。

### SalamanderID2025

Fit 813 张 / 353 个身份。Calib 265 张 / 117 个身份，226 张 Query，39 张 Gallery。

| 候选 | 唯一图对 | 真实正对覆盖 | 各分支原缓存→补齐 |
| --- | ---: | ---: | --- |
| all | 34980 | 390/390 | aliked 383→34980，disk 383→34980 |
| blend_05 | 3156 | 94/390 | aliked 85→3156，disk 85→3156 |
| blend_20 | 5491 | 123/390 | aliked 131→5491，disk 131→5491 |
| blend_50 | 9755 | 157/390 | aliked 167→9755，disk 167→9755 |

| 原阈值对照 (blend Top-20) | ARI | AMI | Precision | Recall | 误合并 | 误拆分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_historical | 0.14322 | 0.22704 | 1.00000 | 0.07797 | 0 | 272 |
| baseline_historical_full | 0.33872 | 0.49222 | 0.91176 | 0.21017 | 6 | 233 |
| baseline_refit_sparse | 0.03296 | 0.05313 | 1.00000 | 0.01695 | 0 | 290 |
| baseline_refit_calib_complete | 0.11978 | 0.18542 | 1.00000 | 0.06441 | 0 | 276 |
| baseline_refit_full | 0.11383 | 0.17506 | 1.00000 | 0.06102 | 0 | 277 |
| lgbm | 0.32604 | 0.47952 | 1.00000 | 0.19661 | 0 | 237 |
| local_lgbm | 0.32604 | 0.47952 | 1.00000 | 0.19661 | 0 | 237 |
| aliked_lgbm | 0.30031 | 0.43916 | 0.96364 | 0.17966 | 2 | 242 |
| disk_lgbm | 0.32131 | 0.47221 | 1.00000 | 0.19322 | 0 | 238 |

| 候选和评分 | 策略 | 阈值 | Mixed ARI | Known ARI | Unknown ARI |
| --- | --- | ---: | ---: | ---: | ---: |
| all / baseline_refit_full | average | 0.05 | 0.40642 | 0.42767 | 0.41081 |
| all / lgbm | average | 0.1 | 0.46388 | 0.43748 | 0.47356 |
| all / local_lgbm | average | 0.1 | 0.45176 | 0.43748 | 0.45553 |
| all / aliked_lgbm | average | 0.1 | 0.41988 | 0.42767 | 0.41652 |
| all / disk_lgbm | average | 0.15 | 0.47004 | 0.43748 | 0.47873 |
| blend_05 / baseline_refit_full | average | 0.05 | 0.32306 | 0.34176 | 0.31448 |
| blend_05 / lgbm | average | 0.15 | 0.34369 | 0.34176 | 0.34145 |
| blend_05 / local_lgbm | average | 0.05 | 0.34426 | 0.33743 | 0.34774 |
| blend_05 / aliked_lgbm | average | 0.15 | 0.30697 | 0.34176 | 0.28940 |
| blend_05 / disk_lgbm | chinese_whispers | 0.3 | 0.33074 | 0.30739 | 0.33512 |
| blend_20 / baseline_refit_full | average | 0.05 | 0.35022 | 0.33318 | 0.35275 |
| blend_20 / lgbm | average | 0.15 | 0.37980 | 0.34176 | 0.39487 |
| blend_20 / local_lgbm | average | 0.05 | 0.37788 | 0.34537 | 0.39767 |
| blend_20 / aliked_lgbm | average | 0.05 | 0.34130 | 0.32901 | 0.34083 |
| blend_20 / disk_lgbm | average | 0.15 | 0.37423 | 0.32474 | 0.38896 |
| blend_50 / baseline_refit_full | average | 0.05 | 0.36806 | 0.39731 | 0.36199 |
| blend_50 / lgbm | average | 0.1 | 0.41162 | 0.40674 | 0.41811 |
| blend_50 / local_lgbm | average | 0.05 | 0.40031 | 0.40793 | 0.40979 |
| blend_50 / aliked_lgbm | independent_average | 0.05 | 0.35571 | 0.38376 | 0.36234 |
| blend_50 / disk_lgbm | chinese_whispers | 0.3 | 0.41539 | 0.37486 | 0.42543 |

Fit-only 基准 blend_50 / average / 0.05。选出 disk_lgbm / blend_50 / chinese_whispers / 0.3。进入 Confirm。

Top-50 覆盖 14 / 179 个俯视–侧视正对。全图对的最佳 Calib ARI 为 0.47004，作为候选截断诊断。

### SeaTurtleID2022

Fit 2463 张 / 263 个身份。Calib 824 张 / 88 个身份，736 张 Query，88 张 Gallery。

| 候选 | 唯一图对 | 真实正对覆盖 | 各分支原缓存→补齐 |
| --- | ---: | ---: | --- |
| blend_05 | 9813 | 2219/3853 | aliked 277→9813，disk 277→9813 |
| blend_20 | 16677 | 2885/3853 | aliked 356→16677，disk 356→16677 |
| blend_50 | 30800 | 3066/3853 | aliked 411→30800，disk 411→30800 |
| dino_05 | 10303 | 711/3853 | aliked 238→10303，disk 238→10303 |
| dino_20 | 18968 | 1051/3853 | aliked 352→18968，disk 352→18968 |
| dino_50 | 35761 | 1387/3853 | aliked 450→35761，disk 450→35761 |

| 原阈值对照 (blend Top-20) | ARI | AMI | Precision | Recall | 误合并 | 误拆分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_historical | 0.03466 | 0.07914 | 1.00000 | 0.01784 | 0 | 3138 |
| baseline_historical_full | 0.33757 | 0.52743 | 0.99244 | 0.20532 | 5 | 2539 |
| baseline_refit_sparse | 0.00000 | 0.00000 | — | 0.00000 | 0 | 3195 |
| baseline_refit_calib_complete | 0.00000 | 0.00000 | — | 0.00000 | 0 | 3195 |
| baseline_refit_full | 0.00000 | 0.00000 | — | 0.00000 | 0 | 3195 |
| mega_l_raw | 0.76332 | 0.81569 | 0.95857 | 0.63725 | 88 | 1159 |
| mega_l_monotonic | 0.68232 | 0.74358 | 0.99760 | 0.52144 | 4 | 1529 |
| lgbm | 0.71272 | 0.78347 | 0.99832 | 0.55712 | 3 | 1415 |

| 候选和评分 | 策略 | 阈值 | Mixed ARI | Known ARI | Unknown ARI |
| --- | --- | ---: | ---: | ---: | ---: |
| blend_05 / baseline_refit_full | independent_average | 0.05 | 0.66656 | 0.75619 | 0.73228 |
| blend_05 / mega_l_raw | average | 0.65 | 0.77046 | 0.80389 | 0.79072 |
| blend_05 / mega_l_monotonic | average | 0.15 | 0.78424 | 0.80550 | 0.79073 |
| blend_05 / lgbm | chinese_whispers | 0.2 | 0.82085 | 0.84097 | 0.82770 |
| blend_20 / baseline_refit_full | independent_average | 0.1 | 0.62000 | 0.73964 | 0.63555 |
| blend_20 / mega_l_raw | average | 0.65 | 0.77046 | 0.80389 | 0.79072 |
| blend_20 / mega_l_monotonic | average | 0.15 | 0.78424 | 0.80550 | 0.79073 |
| blend_20 / lgbm | chinese_whispers | 0.25 | 0.83273 | 0.84732 | 0.83604 |
| blend_50 / baseline_refit_full | average | 0.15 | 0.51612 | 0.61300 | 0.47266 |
| blend_50 / mega_l_raw | average | 0.65 | 0.77046 | 0.80389 | 0.79072 |
| blend_50 / mega_l_monotonic | average | 0.15 | 0.78424 | 0.80550 | 0.79073 |
| blend_50 / lgbm | chinese_whispers | 0.25 | 0.83278 | 0.85632 | 0.82931 |
| dino_05 / baseline_refit_full | chinese_whispers | 0.25 | 0.23822 | 0.27560 | 0.21281 |
| dino_05 / no_mega_lgbm | average | 0.05 | 0.28212 | 0.32255 | 0.25398 |
| dino_20 / baseline_refit_full | chinese_whispers | 0.25 | 0.29794 | 0.33611 | 0.27849 |
| dino_20 / no_mega_lgbm | average | 0.05 | 0.34230 | 0.36244 | 0.33186 |
| dino_50 / baseline_refit_full | chinese_whispers | 0.3 | 0.34730 | 0.39077 | 0.31824 |
| dino_50 / no_mega_lgbm | average | 0.05 | 0.38490 | 0.43267 | 0.35968 |

Fit-only 基准 blend_05 / independent_average / 0.05。选出 lgbm / blend_50 / chinese_whispers / 0.25。进入 Confirm。

- 无 Mega LightGBM的最佳 Calib ARI 为 0.38490。
- Mega-L 原始余弦的最佳 Calib ARI 为 0.77046。
- Mega-L 单调校准的最佳 Calib ARI 为 0.78424。
- Mega-L + 局部 + LightGBM的最佳 Calib ARI 为 0.83278。


## 冻结后的独立 Confirm

全部完成。

| 物种 | 图像/身份 | 基准→新版 ARI | AMI | Precision | Recall | 误合并 | 误拆分 | 发布决定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LynxID2025 | 143/11 | 0.38313 → 0.55118 | 0.58975 → 0.67120 | 0.99453 → 0.99412 | 0.28356 → 0.43965 | 3 → 5 | 1377 → 1077 | 更新 |
| SalamanderID2025 | 310/117 | 0.35833 → 0.31762 | 0.51891 → 0.48701 | 0.86290 → 0.91000 | 0.22912 → 0.19486 | 17 → 9 | 360 → 376 | 沿用 基线提交 |
| SeaTurtleID2022 | 1801/87 | 0.61635 → 0.90144 | 0.79943 → 0.90473 | 0.91631 → 0.98323 | 0.47094 → 0.83565 | 1403 → 465 | 17258 → 5361 | 更新 |

猞猁 Confirm 只有 11 个身份。海龟由 1,802 张图像精确去重为 1,801 张。

## 官方推理

完成 2409 张 Query 的提交格式核验。仍用 基线提交 的物种为 SalamanderID2025、TexasHornedLizards。
提交文件 SHA-256 为 `3b762d452f604b6da37a3b4d5896fa6c20f84185b2839a4f0f63cf1ddd6ed0b3`。未上传 Kaggle，无新增线上分数。

官方推理与导出用时 9.84 分钟。各物种簇数为 LynxID2025 160、SalamanderID2025 643、SeaTurtleID2022 185、TexasHornedLizards 216。
LynxID2025 复用补充缓存中的 1,008 条分支描述子，新提取 10 条。图库身份冲突的中间簇有 0 个。
SeaTurtleID2022 复用补充缓存中的 2,022 条分支描述子，新提取 120 条。图库身份冲突的中间簇有 1 个。
联合聚类在导出时按每张 Query 得分最高的图库身份锚定。该检查仅记录结构，官方 Query 身份未知。

角蜥无监督对照共 274 张图像、37,401 条匹配。候选使用相同活跃边预算，最终保留 基线提交。

| 角蜥对照 | 簇数 | 单例 | Top-5 互惠率 | 与 ALIKED 邻居 Jaccard |
| --- | ---: | ---: | ---: | ---: |
| DINOv2 | 223 | 183 | 0.47737 | 0.02808 |
| Mega-L | 241 | 220 | 0.46131 | 0.02382 |
| Mega-L + ALIKED | 217 | 181 | 0.53431 | 0.37972 |
| ALIKED | 216 | 180 | 0.54891 | 1.00000 |

运行命令在 README 的 最终模型评估 节。每个物种的完整指标、模型、图对覆盖和 GPU 资源见相邻 JSON 和日志。
