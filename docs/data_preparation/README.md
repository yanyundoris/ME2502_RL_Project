# 数据下载、预处理与汇总

代码位于 `src/decisionrl/data/`，包含分类数据、决策类数据和软标签基准三条处理流程。
脚本来源及版本记录见 [provenance.json](provenance.json)。

## 安装与入口

Python 3.9+，在项目根目录运行：

```sh
python3 -m pip install -e '.[data]'
python3 -m decisionrl.data --help
```

所有阶段默认使用仓库的 `data/`。指定其他数据目录：

```sh
python3 -m decisionrl.data sample --data-root /path/to/data --limit 100000 --seed 42
```

也可设置 `DECISIONRL_DATA_ROOT`，或通过 `PYTHONPATH=src python3 -m decisionrl.data ...` 运行。
重新处理时，为新一轮输出指定新的数据目录。

## 目录与输出

| 内容 | 数据根目录下的位置 |
|---|---|
| 分类源 CSV | `raw/classification/` |
| 决策类原始文件 | `raw/decisions/` |
| 软标签基准原始文件 | `raw/benchmarks/` |
| 分类 JSONL | `processed/classification/` |
| 决策类 JSONL | `processed/decisions/` |
| 分层抽样结果 | `processed/decisions_sample/` |
| 任务合并结果 | `processed/decisions_merged/` |
| 软标签提取中间产物 | `processed/extractions/` |
| 七路软标签来源归集 | `processed/soft_sources/` |
| 软标签 JSONL、校验和分桶报告 | `processed/softlabel_delivery/` |

JSONL 记录包含 `state`、`questions`、`gold`；每个问题的 `gold.probabilities`
与候选项对应，题型包括 `choice`、`noul` 和 `score`。

## 分类数据

```sh
python3 -m decisionrl.data download-classification
python3 -m decisionrl.data convert-classification
```

数据来源为 AG News、Emotion、SMS Spam、BANKING77 和 CLINC OOS plus。
CLINC150 由 CLINC OOS plus 过滤 `oos` 得到，因此转换后包含六个数据集。
SMS Spam 使用 `noul` 题型，其余使用 `choice`；分类监督以 one-hot 概率表示。

## 决策类数据

```sh
python3 -m decisionrl.data download-sources --group decisions --list
python3 -m decisionrl.data download-sources --group decisions
python3 -m decisionrl.data convert-decisions
python3 -m decisionrl.data validate
python3 -m decisionrl.data count
python3 -m decisionrl.data sample --limit 100000 --seed 42
python3 -m decisionrl.data merge
```

来源包括 eikos、DecisionPivot、tasksource、Open-Jev、procedural typed decisions
和 typed-decisions-synth。下载版本记录在原始文件目录的 `download_manifest.json`。

`validate` 同时检查分类和决策两条流程，需要先完成这两部分的下载和转换。
校验内容包括源标签对应关系、候选项、概率和问题 ID。
`count` 分别统计场景数和决策项数，向标准输出打印 Markdown 汇总表。

抽样按每个输入任务文件夹分配上限，并按文件记录数比例分层。
`--seed` 指定随机种子，默认值为 42；`--limit` 默认值为 100000。
合并阶段将同一数据集的任务写入 `decisions_merged/`，按问题连续编号，输入保留在
`decisions_sample/`。

## 软标签基准

```sh
python3 -m decisionrl.data download-sources --group benchmarks --list
python3 -m decisionrl.data download-sources --group benchmarks
python3 -m decisionrl.data extract-s1-jev
python3 -m decisionrl.data extract-minojev-sys1cal
python3 -m decisionrl.data extract-opendecisions-jevalt
python3 -m decisionrl.data assemble-softlabels
python3 -m decisionrl.data convert-softlabels
python3 -m decisionrl.data validate-softlabels
python3 -m decisionrl.data verify-softlabels
```

| 提取阶段 | 数据来源 |
|---|---|
| `extract-s1-jev` | S1-Arena、jev-bench |
| `extract-minojev-sys1cal` | minojev、Sys1Cal |
| `extract-opendecisions-jevalt` | OpenDecisions、jevalt-data、jevalt-bench |

S1-Arena 和 jev-bench 的原始文件由 `extract-s1-jev` 下载；已准备原始文件时，
使用 `extract-s1-jev --no-download`。其余基准由 `download-sources --group benchmarks` 下载。

`assemble-softlabels` 将各提取阶段的 non-onehot 记录归集到七个来源目录。
`convert-softlabels` 统一题型、候选和概率字段，按来源与 split 输出 JSONL。
`validate-softlabels` 生成 `validation_report.json`；`verify-softlabels`
按最大概率分桶，生成 `verify_soft_report.json`。

## 来源分析

```sh
python3 -m decisionrl.data analyze-labels
```

该阶段联网读取上游数据，汇总字段、题型和标签分布。

## 运行测试

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
