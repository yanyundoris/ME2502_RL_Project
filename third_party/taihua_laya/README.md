# Taihua Chen · Laya Training Source

组员 **Taihua Chen** 的 SFT/RLCD 训练代码及所需 Laya 依赖。

- 来源：组员 Taihua Chen 提供的训练代码
- 分支：`main`
- 提交：`79e2bd2b15fb69791d20e25ae69084e658697e28`
- 文件清单与 SHA-256：[UPSTREAM.json](UPSTREAM.json)
- 许可证：[Apache-2.0](LICENSE)

## 目录

| 路径 | 内容 |
|---|---|
| `laya/` | 决策模型、输入编码、训练目标及 SDK 依赖 |
| `research/training/eurobert/` | 采样、打包、优化器、检查点、状态捕获和日志 |
| `research/training/eurobert/scripts/` | SFT、RLCD 与模型导出入口 |
| `research/training/eurobert/configs/` | 原始超参数和数据混合配方 |
| `research/training/eurobert/tests/` | 原始训练回归检查 |

来源文件保持原有内容及目录结构，配方记录原实验的数据路径、来源数量与摘要。
项目入口、环境和命令见[训练说明](../../docs/training/README.md)。
