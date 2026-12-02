# Python 项目代码

`decisionrl/data/` 提供数据下载、格式转换、校验、抽样、合并和统计工具。

在项目根目录执行：

```sh
python3 -m pip install -e '.[data]'
python3 -m decisionrl.data --help
```

也可以用 `PYTHONPATH=src python3 -m decisionrl.data ...` 运行各阶段。

- [数据流程与命令](../docs/data_preparation/README.md)
- [数据目录](../data/README.md)
- [报告绘图脚本](../reports/final/README.md)
