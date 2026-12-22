# 生成

本目录保存天然肽与修饰肽生成代码、图表示对照代码和生成结果。天然肽生成代码在 `natural/`，权重在 `models/natural/`。

当前主方法是 REP-004 经验编码，加上条件流匹配、终点分布项和路径动作。官方 REP-004 整肽重建率 99.53%。三种子条件匹配 85.32%，模板合法率 98.10%。在不同“来源肽 + 条件”输入上，主方法 Uniqueness 为 96.94%、97.21%、96.39%。这些数字不是抗菌活性。

```sh
python -m app.cli metrics --device cpu
python -m app.cli reconstruct --seq KWR --d-sites 1 --n-term ACETYLATION --c-amidation
python -m app.cli generate --c-amidation --count 8
python -m app.cli serve --host 127.0.0.1 --port 8766
```

主要文件：

- `graphs.py`：肽记录与化学连接模板
- `model.py`：图模型
- `flow.py`：速度场与积分
- `train_budget_rep004.py`：同预算 REP-004 训练
- `train_main_generator.py`：主生成方法训练
- `eval_uniqueness.py`：Uniqueness 核对
