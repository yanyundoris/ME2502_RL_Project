# Taihua Chen 的 SFT/RLCD 训练代码

训练代码由组员 **Taihua Chen** 提供，
固定提交为 `79e2bd2b15fb69791d20e25ae69084e658697e28`。
源码与配方位于 `third_party/taihua_laya/`，项目入口位于 `src/decisionrl/training/`。

## 模块

以下路径均相对于 `third_party/taihua_laya/`：

| 用途 | 文件 |
|---|---|
| 模型、复合奖励、CE 目标 | `laya/common.py`、`laya/eurobert.py`、`laya/train.py` |
| SFT | `research/training/eurobert/scripts/train_ce2.py` |
| RLCD | `research/training/eurobert/scripts/train_rlonly.py` |
| 输入编码与数据校验 | `research/training/eurobert/data.py` |
| 决策级混合与采样 | `research/training/eurobert/mixing.py` |
| 变长打包与注意力边界 | `research/training/eurobert/packing.py` |
| 优化器、调度与检查点 | `research/training/eurobert/runtime.py` |
| 状态捕获与 SwanLab | `research/training/eurobert/capture.py`、`tracking.py` |
| 模型导出 | `research/training/eurobert/scripts/export_ce2.py` |

报告中的 EuroBERT-610M 基线采用 V5 SFT 配方及 V3 RLCD 数据混合。
配置分别为 `sft1_v5_config.json`、`data_mix_softlabel_v5.yaml` 和
`data_mix_rlcd_softlabel_v3.yaml`，位于 `research/training/eurobert/configs/`。
V5 SFT 每轮 120,000 个决策、1,875 次更新；V3 RLCD 每轮 12,000 个决策、188 次更新，
三轮共 564 次更新。RLCD 使用 log score、0.75 spherical score 和 1.0 RPS 复合奖励。

## 安装与查看

使用 Python 3.10+，在项目根目录运行：

```sh
python3 -m pip install -e '.[training]'
python3 -m decisionrl.training info
python3 -m decisionrl.training sft --help
python3 -m decisionrl.training rlcd --help
python3 -m decisionrl.training export --help
```

## 配置预览

```sh
python3 -m decisionrl.training sft --dry-run \
  --config third_party/taihua_laya/research/training/eurobert/configs/sft1_v5_config.json \
  --data-config third_party/taihua_laya/research/training/eurobert/configs/data_mix_softlabel_v5.yaml
```

预览输出训练参数、来源配额和更新数。模型与数据的路径配置见
[训练配置说明](../../configs/training/README.md)。

## SFT

```sh
python3 -m decisionrl.training sft \
  --config configs/training/local/sft.json \
  --data-config configs/training/local/sft_mix.yaml \
  --out checkpoints/NEW-SFT-RUN \
  --report results/runs/NEW-SFT-RUN \
  --swanlab online
```

训练按 YAML 配方读取数据，校验来源决策数及 SHA-256，保存每轮检查点和 tokenizer。

## RLCD

从 V5 单轮 SFT 的 `epoch-1.pt` 初始化三轮 RLCD：

```sh
python3 -m decisionrl.training rlcd \
  --source checkpoints/SELECTED-V5-SFT-RUN --source-epoch 1 \
  --mixture configs/training/local/rlcd_mix.yaml \
  --epochs 3 --micro 8 --pack-tokens 8192 \
  --encoder-lr 2.5e-6 --head-lr 1e-5 --warmup-updates 57 \
  --out checkpoints/NEW-RLCD-RUN \
  --report results/runs/NEW-RLCD-RUN \
  --swanlab online
```

`--source` 为包含 SFT 训练检查点和 `tokenizer/` 的运行目录。
十步检查使用 `--smoke` 和独立的输出目录。训练入口保留原始的超时、检查点与状态捕获设置。

## 导出

```sh
python3 -m decisionrl.training export \
  --checkpoint checkpoints/NEW-RLCD-RUN/epoch-3.pt \
  --out checkpoints/NEW-RLCD-EXPORTED
```

## CPU 检查

```sh
python3 third_party/taihua_laya/research/training/eurobert/tests/test_ce2.py
python3 third_party/taihua_laya/research/training/eurobert/tests/test_rlonly.py
python3 third_party/taihua_laya/research/training/eurobert/tests/test_mixing.py
python3 third_party/taihua_laya/research/training/eurobert/tests/test_capture.py
python3 third_party/taihua_laya/research/training/eurobert/tests/test_tracking.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
