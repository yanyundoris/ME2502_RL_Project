# 训练配置

Taihua Chen 的原始配方位于
`third_party/taihua_laya/research/training/eurobert/configs/`。

在项目根目录创建当前环境的配置副本：

```sh
mkdir -p configs/training/local
cp third_party/taihua_laya/research/training/eurobert/configs/sft1_v5_config.json configs/training/local/sft.json
cp third_party/taihua_laya/research/training/eurobert/configs/data_mix_softlabel_v5.yaml configs/training/local/sft_mix.yaml
cp third_party/taihua_laya/research/training/eurobert/configs/data_mix_rlcd_softlabel_v3.yaml configs/training/local/rlcd_mix.yaml
```

设置 `sft.json` 的 `base` 和 `data`，以及两份 YAML 的 `root`，指向本机模型和数据目录。
YAML 的 `path` 为来源相对路径，`decisions` 和 `sha256` 分别为决策数与文件摘要。

JSON 保存训练轮数、学习率、有效 batch、warmup 和模型设置；
YAML 保存采样总量、来源启用状态与混合权重。
本地配置副本位于 `local/`，该目录由 `.gitignore` 管理。

运行方法见[训练说明](../../docs/training/README.md)。
