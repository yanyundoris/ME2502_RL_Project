# 数据目录

| 目录 | 内容 |
|---|---|
| `raw/classification/` | 分类数据源 CSV |
| `raw/decisions/` | 决策类原始文件 |
| `raw/benchmarks/` | 软标签基准原始文件 |
| `processed/` | JSONL、抽样、合并和软标签处理结果 |
| `external/` | 其他外部基准 |

数据工具默认使用本目录，可通过 `--data-root` 或 `DECISIONRL_DATA_ROOT` 切换位置。
`raw/`、`processed/` 和 `external/` 的数据内容由 `.gitignore` 管理。

下载来源、阶段命令和输出路径见[数据流程说明](../docs/data_preparation/README.md)。
报告绘图使用的结果 CSV 位于 `reports/final/`。
