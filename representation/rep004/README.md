# 常见修饰肽单调长度表示模型（REP-004）

## 研究问题

在保持常见修饰肽重建能力的前提下，能否用一个连续长度坐标解析地产生前缀式 mask，从而彻底取消 65 类长度分类头和生成后的 mask 投影？

## 数据来源与类型

本版本复用 `data/peptides/with_split.jsonl`，以便和旧模型公平比较。数据由公开的 DBAASP 数据导出记录整理而成，共覆盖未修饰肽、残基级常见修饰、D/L 构型、N 端修饰和 C 端酰胺化。词表包含 13 种非空残基修饰、8 种非空 N 端修饰和 1 种非空 C 端修饰。实际样本数、划分和各类别数量以训练报告及总数据集文档为准。

## 模型逻辑

```text
氨基酸 + 残基修饰 + D/L构型 + N/C端修饰
                    ↓
              多通道Embedding
                    ↓
          两层Transformer Encoder
                    ↓
   [64,16] latent = 1个长度坐标 + 15个内容坐标
                    ↓
       连续长度 → 解析单调occupancy/mask
                    ↓
          两层Transformer Decoder
                    ↓
氨基酸、修饰、构型、N端和C端多任务重建
```

长度坐标在 64 个位置重复保存，解码时取均值；内容坐标保持位置对齐。任意 latent 都只能解码为从第一个位置开始的连续前缀，因此不会出现“中间断裂”的非法 mask，也不需要后处理投影。

## 运行

```bash
PYTHONPATH=src python scripts/train_rep004.py
PYTHONPATH=src python scripts/evaluate_rep004.py
PYTHONPATH=src pytest -q
```

## 预设验收门槛

| 项目 | 门槛 |
|---|---:|
| AA position accuracy | ≥ 99.8% |
| Modification Macro-F1 | ≥ 98.5% |
| Stereo accuracy | ≥ 99.5% |
| N/C terminal accuracy | 均 ≥ 99.5% |
| Clean whole-peptide reconstruction | ≥ 98.0% |
| 任意 latent 的单调前缀 mask | 100% |
| Mask 投影率 | 0% |
| σ=0.10 chemical validity | ≥ 99.0% |
| σ=0.10 whole-peptide reconstruction | ≥ 97.0% |

## 实际训练结果

最佳epoch19；测试AA 99.9773%、修饰Macro-F1 98.9663%、整肽99.5281%；σ=.10整肽
98.9146%、合法率99.9528%；随机latent前缀率100%、投影0。全部预设门槛通过，当前保留。
