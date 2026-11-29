# 候选覆盖、评分选择与独立验证

使用按身份隔离的 Fit、Calib 与 Confirm。候选只使用可获得的全局表征、查询视角和图库身份。邻域预算之外另计图库和固定跨视角候选。用旧拟合参数重现的结果仅作为历史对照。最终比较以同一 Fit 重新估计的固定融合模型为基准。

表中 Blend 表示三编码器融合检索，Top-K 是逐查询的近邻预算。局部证据的消融区分候选遗漏、没有局部匹配证据和已匹配但几何验证失败。Calib 的阈值选择与 Confirm 的最终验证独立。

## 猞猁

Fit 有 524 张图、55 个身份。Calib 有 79 张图、11 个身份，包括 70 张查询和 9 张参考图。

| 候选  |  唯一图对  |  真实正对覆盖 |
| ---  |  ---:  |  ---: |
| blend_05  |  893  |  138/337 |
| blend_20  |  1601  |  248/337 |
| blend_50  |  2687  |  334/337 |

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

多特征 Logistic 在 Blend Top-50 配置中的 Calib Mixed ARI 为 0.39568。将该配置与 Fit 重拟合的固定融合对照送入 Confirm。

## 蝾螈

Fit 有 813 张图、353 个身份。Calib 有 265 张图、117 个身份，包括 226 张查询和 39 张参考图。

| 候选  |  唯一图对  |  真实正对覆盖 |
| ---  |  ---:  |  ---: |
| all  |  34980  |  390/390 |
| blend_05  |  3156  |  94/390 |
| blend_20  |  5491  |  123/390 |
| blend_50  |  9755  |  157/390 |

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

三编码器 Top-50 只覆盖 14/179 对俯视与侧视的同身份图。全图对比较的最佳 Calib ARI 为 0.47004，说明检索限制了能够利用的局部证据。全图对与三编码器 Top-50 均为诊断设置。正式方案使用 DINOv2 Top-5 和额外的跨视角 Top-2。

## 海龟

Fit 有 2,463 张图、263 个身份。Calib 有 824 张图、88 个身份，包括 736 张查询和 88 张参考图。

| 候选  |  唯一图对  |  真实正对覆盖 |
| ---  |  ---:  |  ---: |
| blend_05  |  9813  |  2219/3853 |
| blend_20  |  16677  |  2885/3853 |
| blend_50  |  30800  |  3066/3853 |
| dino_05  |  10303  |  711/3853 |
| dino_20  |  18968  |  1051/3853 |
| dino_50  |  35761  |  1387/3853 |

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

无 MegaDescriptor 的 LightGBM 对照最佳 Calib ARI 为 0.38490。Mega-L 原始余弦、单调校准和与局部证据联合的 LightGBM 分别达到 0.77046、0.78424 和 0.83278。MegaDescriptor 预训练数据可能覆盖同来源海龟图像，缺少逐图清单。

## 独立 Confirm

| 物种 | 图像/身份 | 基准 → 候选 ARI | AMI | Precision | Recall | 误合并 | 误拆分 | 采用方案 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LynxID2025 | 143/11 | 0.38313 → 0.55118 | 0.58975 → 0.67120 | 0.99453 → 0.99412 | 0.28356 → 0.43965 | 3 → 5 | 1,377 → 1,077 | 更新 |
| SalamanderID2025 | 310/117 | 0.35833 → 0.31762 | 0.51891 → 0.48701 | 0.86290 → 0.91000 | 0.22912 → 0.19486 | 17 → 9 | 360 → 376 | 沿用 基线提交 |
| SeaTurtleID2022 | 1,801/87 | 0.61635 → 0.90144 | 0.79943 → 0.90473 | 0.91631 → 0.98323 | 0.47094 → 0.83565 | 1403 → 465 | 17258 → 5361 | 更新 |

表中图像总量含图库。被评分的查询数分别是猞猁 135、蝾螈 259、海龟 1,715。猞猁只有 11 个验证身份。蝾螈候选的 Precision 较高，但 Recall 与 ARI 都低于固定融合，因此采用固定斑点方案。

## 角蜥的无监督对照

对 274 张图像的 37,401 个图对比较邻居关系。在没有公开身份真值的情况下，保留 ALIKED 与局部几何规则。

| 角蜥对照 | 簇数 | 单例 | Top-5 互惠率 | 与 ALIKED 邻居 Jaccard |
| --- | ---: | ---: | ---: | ---: |
| DINOv2 | 223 | 183 | 0.47737 | 0.02808 |
| Mega-L | 241 | 220 | 0.46131 | 0.02382 |
| Mega-L + ALIKED | 217 | 181 | 0.53431 | 0.37972 |
| ALIKED | 216 | 180 | 0.54891 | 1.00000 |

## 官方提交

最终对 2,409 张查询输出了猞猁 160 簇、蝾螈 643 簇、海龟 185 簇和角蜥 216 簇。Kaggle 赛后汇总为 Public ARI 0.51987 和 Private ARI 0.57086，不能分解为逐物种测试 ARI，也不代表正式比赛排名。[技术报告](../../../artifacts/coursework/report.pdf)
