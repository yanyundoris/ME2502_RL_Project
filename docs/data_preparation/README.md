# 数据下载、预处理与汇总代码

## 来源与整理范围

已只读检查 `slai:/data/260010215/project/preprocess`，并从
`/Users/yanyunliu/project` 及其 `benchmark/` 子目录找回 14 个 Python 脚本。
本地的 `validate_jsonl.py` 和 `merge_sample.py` 比服务器版本更新，采用本地版本。
原始脚本已单独提交为 `4c4098c`；原文件路径、SHA-256 和服务器版本对比记录在
[provenance.json](provenance.json)。本次没有复制任何数据集、模型或运行结果。

整理后的入口为 `src/decisionrl/data/`。原有标签字典、题型映射、源数据过滤条件和
split 语义保留；补充了统一路径、阶段入口、缺失的原始文件下载/提取结果归集入口和离线测试。

## 环境与命令入口

Python 3.9+；下载、Parquet 处理和来源分析需安装可选依赖：

```sh
python3 -m pip install -e '.[data]'
python3 -m decisionrl.data --help
```

也可不安装项目，使用 `PYTHONPATH=src python3 -m decisionrl.data ...`。
所有阶段默认使用仓库的 `data/`，可通过 `--data-root /path/to/data` 或
`DECISIONRL_DATA_ROOT` 指定服务器上的数据目录。这里指新的数据根目录，
不是旧 `~/project` 目录本身；旧数据需要按下表对应放置，代码不会自动移动源数据。

| 用途 | 数据根目录下的位置 |
|---|---|
| 分类源 CSV | `raw/classification/` |
| 决策类原始文件 | `raw/decisions/` |
| 概率基准原始文件 | `raw/benchmarks/` |
| 分类 JSONL | `processed/classification/` |
| 决策类 JSONL | `processed/decisions/` |
| 分层抽样结果 | `processed/decisions_sample/` |
| 非破坏性合并结果 | `processed/decisions_merged/` |
| 三组软标签提取中间产物 | `processed/extractions/` |
| 归集后的七路软标签来源 | `processed/soft_sources/` |
| 转换结果、校验和分桶报告 | `processed/softlabel_delivery/` |

这些输出均位于原有 Git 忽略的数据目录中。写入型阶段拒绝覆盖已有非空输出目录；
重新处理请使用新的 `--data-root`，或自行归档旧输出。下载缓存可复用。

## 1. 分类数据：下载 → 转换 → 校验

```sh
python3 -m decisionrl.data download-classification
python3 -m decisionrl.data convert-classification
```

`download_datasets.py` 沿用原来的五路来源：AG News、Emotion、SMS Spam、
BANKING77 和 CLINC OOS plus；后者还导出去掉 `oos` 的 CSV，因此转换后为六个数据集。
SMS Spam 转换为 `noul`，其余为 `choice`；输出保留原始标签的 one-hot 监督。
分类下载沿用原脚本的上游默认版本，并不声明与历史原始文件字节一致。

## 2. 决策类数据：下载 → 转换 → 校验 → 抽样 → 合并/统计

```sh
python3 -m decisionrl.data download-sources --group decisions --list
python3 -m decisionrl.data download-sources --group decisions
python3 -m decisionrl.data convert-decisions
python3 -m decisionrl.data validate
python3 -m decisionrl.data count
python3 -m decisionrl.data sample --limit 100000 --seed 42
python3 -m decisionrl.data merge
```

`download-sources` 是本次新增的补全入口，仅在实际执行时访问网络，
首次解析 HF commit SHA 并写入原始文件目录的 `download_manifest.json`，后续复用该版本。
来源目录结构与恢复出的转换脚本一致，包括 eikos、DecisionPivot、tasksource、Open-Jev、
procedural typed decisions 和 typed-decisions-synth。

`validate` 同时检查分类和决策两条流程，需先准备这两部分的源数据及转换结果。
校验保留原来的源文件逐行交叉核对，验证 gold、候选、概率合法性和 ID。
`count` 分开统计场景条数与决策项数，并向标准输出打印 Markdown 汇总表；
`analyze-labels` 会联网分析上游来源的标签结构，属于可选审计入口。

抽样上限作用于每个输入任务文件夹，按文件记录数比例分配名额；合并后的数据集总量可能超过该上限。
新代码以 SHA-256 构造稳定种子，修复原来 Python `hash()` 导致跨进程不可复现的问题，
因此不保证与旧抽样文件逐字相同。
合并写入独立目录，保留所有输入任务目录，并按问题连续编号，避免多问题记录的 ID 碰撞。

## 3. 软标签：下载 → 提取 → 归集 → 格式转换 → 校验/汇总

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

S1-Arena/jev-bench 由原 `extract_s1_jev_softlabels.py` 自带的下载逻辑获取，
其余原始文件由新增的 `download-sources` 获取。若已准备 S1/jev 原始文件，
可用 `extract-s1-jev --no-download`。Jevalt 的两个仓库现在分目录存放，避免混用文件。
提取脚本不再把历史写死的 revision 冒充本次输入版本，未知时保留空的版本记录。

归集阶段只取各来源 non-onehot 输出，排除已经包含在逐 split 文件中的 `TRAIN_ONLY` 合集，
避免训练记录重复。`verify-softlabels` 的 max-probability 桶是分布形状统计，不能单凭桶名
认定标签就是准确的真实概率。

原始程序与已交付数据的边界需要区分：

- 恢复出的转换脚本包含七路软标签来源；服务器交付目录额外的 `open_jev/calib_soft.jsonl`
  没有对应的独立交付归集脚本，本次不虚构这一产物。
- 保留源 split 语义，例如 OpenDecisions 在恢复脚本中归为 `validation`，
  与后来交付 README 的 `test` 命名不同；本次不自动改名或将评测集并入训练。
- CLINC150 是 CLINC OOS plus 的子集，并非互不重叠；混合时需处理重复。
- S1-Arena 的 test、各来源 test/ood、Jevalt 的 calib 应维持各自评测/校准用途。

## 已修复的整理问题与验证范围

除了路径和 import 整理，还消除了 import 时扫描数据目录、汇总脚本 import 即执行、
原始转换阶段删除旧目录、软标签空目录误报 PASS，以及合并时丢弃未知 split 的问题。
typed-decisions-synth 原 main 遗漏的转换步骤现已接回。

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

测试仅使用合成记录，覆盖六个分类转换/源标签校验、不同 `PYTHONHASHSEED` 下抽样一致性、
多问题合并与源文件保留、覆盖拒绝、软标签规范化、异常概率/重复键/重复 ID 拒绝、
synth 重建及排除重复 TRAIN_ONLY 合集。本次没有执行生产数据下载或全量重建，
不能将这些离线测试视为历史最终数据集的复现验证。

接口参考：[HF 数据加载](https://huggingface.co/docs/datasets/loading)、
[HF 数据仓库版本信息](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api)。
