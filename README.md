# BB-AMP-Generator

## 介绍

BB-AMP-Generator 是一套用于生成天然肽和修饰肽的方法。本仓库包含代码、处理后的数据划分、生成与分类权重，并提供本地网页、命令行和 Python API。

天然肽从随机噪声生成，长度可指定为 5 到 30。修饰肽可以从头生成，也可以根据输入的天然肽序列生成。修饰条件包括 C 端酰胺化、D 型残基、N 端乙酰化和 N 端长链酰化。天然肽由流匹配模型从噪声写出序列。修饰肽在连续表示上完成：编码器写出天然肽表示，条件流匹配按修饰条件运输，解码器再读回完整肽记录。

生成之后，同一流程可以重建肽记录、检查模板连接、绘制二维结构，并给出理化性质以及抗菌活性、溶血性、细胞毒性、溶解性、稳定性、MIC 和 HC50 的模型分数。网页使用的 MIC 和 HC50 权重托管在 [Hugging Face](https://huggingface.co/BaiLu1619/bb-amp-weights)。上述性质分数来自预测模型。

## 功能

- 从噪声生成天然肽，并可指定长度
- 对选中的天然肽继续修饰，或从头生成修饰肽
- 支持输入天然肽序列作为修饰来源
- 重建完整肽记录，并检查模板连接
- 用 RDKit 显示二维结构
- 给出理化性质，以及抗菌活性、溶血性、细胞毒性、溶解性、稳定性、MIC 和 HC50 的模型分数

性质分数来自预测模型。

## 环境要求

- Python 3.10 及以上
- PyTorch
- RDKit
- ESM-2，用于天然肽生成和性质模型

在仓库根目录创建虚拟环境并安装依赖：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

CUDA GPU 可选。演示可以在 CPU 上运行。

## 快速开始

克隆仓库，安装依赖，并下载网页使用的 MIC / HC50 权重：

```sh
git clone https://github.com/BaiLu1619/BB-AMP-Generator.git
cd BB-AMP-Generator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_weights.py
bash scripts/serve.sh
```

然后打开 [http://127.0.0.1:8766](http://127.0.0.1:8766)。

页面上可以：

1. 生成天然肽，并查看这一批的质量指标
2. 勾选生成的天然肽，再设定修饰条件
3. 从头生成修饰肽，或根据输入序列生成修饰肽
4. 重建一条肽记录，并查看二维结构

如果暂时不下载 MIC / HC50 权重，生成、重建和分类分数仍可运行。

## 使用方法

### 网页

```sh
bash scripts/serve.sh
```

可用环境变量：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `PYTHON` | `python` | Python 解释器 |
| `HOST` | `127.0.0.1` | 监听地址 |
| `PORT` | `8766` | 监听端口 |
| `DEVICE` | `cpu` | `cpu`、`cuda` 或 `auto` |

### 命令行

生成天然肽：

```sh
python -m app.cli generate --from-noise --length 12 --count 4 --device cpu
```

根据输入序列生成修饰肽：

```sh
python -m app.cli generate --seq GIGKFLHSAKKFGKAFVGEIMNS --c-amidation --count 1 --device cpu
```

重建一条肽记录：

```sh
python -m app.cli reconstruct --seq KWR --d-sites 1 --n-term ACETYLATION --c-amidation --device cpu
```

打印当前保留的生成指标：

```sh
python -m app.cli metrics --device cpu
```

### Python API

```python
from app.generator import PeptideGenerator

model = PeptideGenerator("cpu")
result = model.generate(
    {"c_amidation": True, "has_d": False, "n_term": "NONE"},
    n=2,
    sequences=["GIGKFLHSAKKFGKAFVGEIMNS"],
)
print(result["samples"][0]["generated"]["display"])
```

示例序列见 [`examples/sequences.txt`](examples/sequences.txt)。

## 目录结构

```text
.
├── app/                 网页、命令行和 Python API
├── data/                天然肽与修饰肽数据
│   ├── peptides/
│   └── modified_peptides/
├── examples/            示例序列
├── generation/          天然肽与修饰肽生成代码与结果
│   └── natural/         天然肽生成
├── models/              编码器、流模型、天然肽生成和分类权重
│   └── natural/
├── prediction/          性质预测代码与结果
├── representation/      REP-004 表示模型与划分编号
├── scripts/             辅助脚本
├── requirements.txt
└── README.md
```

## 模型文件

生成模型和分类模型体积较小，随本仓库一起提供：

| 用途 | 路径 | 大约大小 |
|---|---|---|
| 编码器 | `models/encoder.pt` | 2.3 MB |
| 流模型 | `models/flow.pt` | 1.6 MB |
| 天然肽生成 | `models/natural/` | 15 MB |
| 性质分类模型 | `models/classifiers/*.pkl` | 0.5–3.1 MB |

网页里的 MIC 和 HC50 使用另外两个 ESM-2 650M 微调权重，可在 Hugging Face 找到：

[https://huggingface.co/BaiLu1619/bb-amp-weights](https://huggingface.co/BaiLu1619/bb-amp-weights)

下载这两个文件：

```sh
python scripts/download_weights.py
```

下载后，文件会放到：

- `models/ecoli_mic_sequence_finetune.pt`
- `models/hc50_sequence_finetune.pt`
