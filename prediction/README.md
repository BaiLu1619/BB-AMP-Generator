# 性质预测

本目录保存 MIC、HC50 和其他肽性质的预测代码与结果。

```sh
cd prediction
python test_metrics.py -v
python eval_multiobjective_metrics.py
python audit_properties.py
python collect_prediction_data.py
python test_zdt.py -v
python eval_zdt.py
python split_predictor_finetune.py
python train_predictor_finetune.py
python score_generated_mic.py
python split_mic_hc50.py
python train_mic_hc50.py
```

结果目录：

- `results/multiobjective_metrics/`：多目标分布指标
- `results/prediction_data/`：预测数据收集
- `results/zdt_benchmark/`：ZDT 基准
- `results/predictor_finetune/`：较小划分上的微调
- `results/generated_mic/`：生成结果的预测 MIC
- `results/mic_hc50/`：MIC / HC50 划分与训练结果
- `results/classifiers/`：分类模型训练输出

网页使用的 MIC / HC50 权重在仓库根目录的 `models/`。
