# V007 正式表示学习协议（Graph Representation Baseline）

状态：脚手架已就绪，等待正式训练写入 `runs/formal_*`。不覆盖 `runs/seed{17,18,19}` 预实验结果。

## 科学问题

1. 在**同数据、同预算**下，双层图 AE 是否达到或接近 REP-004 AE 的重建能力？
2. 在**固定残基属性掩码**下，原子分支能否补足缺失标签（相对关原子分支）？
3. 模板图经 RDKit 审查后，是否足以作为结构输入？

## 固定不变

- 数据：`common_modified_ot_v1` + core4 划分；排除 D-Gly
- 验证：全部合格 `target_val`（788）用于最终报告；可用子集做过程监控
- 种子：17 / 18 / 19
- 输出：新目录，禁止覆盖已有 `report.json` / `.pt`
- 测试集：只登记 ID，不训练不评估

## 实验矩阵

| ID | 模型 | 关键开关 | 命令要点 |
|---|---|---|---|
| F0 | REP-004 AE 同预算 | `token_dim=48` | `train_budget_rep004.py` |
| F1 | Graph AE both | `--ae --pool mean --flow 0` | `run.py` |
| F2 | Graph AE atom-only | `--ae --controls` 中的 atom | 同 F1 预算 |
| F3 | Graph AE residue-only | residue 分支 | 同 F1 预算 |
| M1 | 掩码 + both | `--attr-mask aa,stereo --ae --controls` | 固定掩码 |
| M2 | 掩码 + atom | 同上矩阵内 | 与 M1 同 ID |
| C0 | RDKit 审查 | 全库 sanitize + 天然肽对照 | `chem_validate.py` |

默认正式预算（可按显存调整，但三模型必须一致）：

```text
--train -1 --val -1 --steps 3000 --batch-size 64 --width 128 --lr 0.001 --device cuda
```

小规模冒烟（已支持）：

```text
--train 256 --val 96 --steps 300 --batch-size 32 --width 48 --device cuda
```

## 成功标准

1. **RDKit**：天然无修饰 L 肽重原子数与 `MolFromSequence` 一致率 ≥ 99%；全库严格 sanitize 与宽松 sanitize（跳过 kekulize）分开报告。
2. **同预算对照**：F1 相对 F0，整肽全对率差距 ≤ 2 个百分点，或明确记录失败并保留 REP-004。
3. **掩码消融**：三个种子上，M1 相对 M2 的掩码位点联合准确率平均提升 ≥ 2 个百分点，且完整输入整肽下降 ≤ 1 个百分点。

任一标准不满足则不升级为正式系统表示，不进入 Graph VAE / CFM / BB 全量训练。

## 已完成的工程审查（2026-12-17）

`chem_validate.py` 全库 10,388 条：

| 检查 | 结果 |
|---|---|
| 天然肽重原子数 vs `MolFromSequence` | **1380/1380 一致** |
| 宽松 sanitize（跳过 kekulize） | **10388/10388 通过** |
| 严格 sanitize | 4413 通过 / 5975 失败（芳香侧链 kekulize） |

结论：原子计数与价态层面可用；严格芳香 kekulize 仍是模板图已知缺口，正式训练前须在报告中分开披露，不能把严格 sanitize 失败当成数据损坏。

GPU 冒烟已写入：`runs/formal_smoke_s17`、`runs/mask_seedmoke_s17`、`runs/encoder_seedmoke`（小预算，仅验证管线）。

## 推荐执行顺序

```bash
# 0) 测试 + 化学审查
/home/pengshiyu/.conda/envs/peptune/bin/python test_graph.py -v
/home/pengshiyu/.conda/envs/peptune/bin/python chem_validate.py --out runs/formal_chem_validate.json

# 1) GPU 冒烟（新目录）
/home/pengshiyu/.conda/envs/peptune/bin/python run.py \
  --out runs/formal_smoke_s17 --seed 17 --device cuda --ae --flow 0 --controls

# 2) 属性掩码消融（协议关键项）
/home/pengshiyu/.conda/envs/peptune/bin/python run.py \
  --out runs/mask_seed17 --seed 17 --device cuda --ae --flow 0 \
  --attr-mask aa,stereo --controls

# 3) 同预算 REP-004
/home/pengshiyu/.conda/envs/peptune/bin/python train_budget_rep004.py \
  --out runs/encoder_seed17 --seed 17 --device cuda \
  --match-report runs/mask_seed17/report.json
```

全量三种子脚本见 `launch_formal.sh`。
