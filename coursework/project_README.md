# AnimalCLEF 2026 课程项目

课程压缩包中的技术报告和汇报介绍四种动物的个体识别任务、实验比较以及局限性。提交文件在 Kaggle 赛后评估中取得 Public ARI 0.51987 和 Private ARI 0.57086，两项均为四物种汇总结果。

## 提交文件验证

需要 Python 3.10。在本目录安装依赖。数据目录须保留官方 `animal-clef-2026.zip` 以及解压出的 `metadata.csv`、`sample_submission.csv`。

```bash
python -m pip install -r requirements.txt
DATA_DIR='<DATA_DIR>'
python scripts/replay_submission.py verify --raw "$DATA_DIR" --csv submission.csv
```

## 最终预测重放

解压单独交付的模型包。将 `FINAL_MODELS_DIR` 指向解压出的 `final_models`，将 `PROJECT_CACHE_DIR` 指向已有全局特征和局部匹配结果的工作区。输出目录应尚未创建。

```bash
PROJECT_CACHE_DIR='<PROJECT_CACHE_DIR>'
FINAL_MODELS_DIR='<FINAL_MODELS_DIR>'
OUTPUT_DIR='<OUTPUT_DIR>'
python scripts/replay_submission.py replay --raw "$DATA_DIR" --project "$PROJECT_CACHE_DIR" \
  --models "$FINAL_MODELS_DIR" --out "$OUTPUT_DIR"
```

重放在已有特征和匹配记录上重新计算图对分数与身份分组。它不从原始图像提取特征。输入清单与上游许可分别见[复现指南](https://github.com/GuiNing02/animalclef-2026/blob/main/docs/experiments.md)和课程包中的模型来源说明。
