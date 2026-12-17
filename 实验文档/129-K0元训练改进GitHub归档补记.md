# K0 元训练改进 GitHub 归档补记

本文件记录 2026-12-17 的 GitHub 发布位置、PR 状态和归档边界。实验目录本身不带 Git 元数据，GitHub 仓库内容是单独建立的发布副本。

归档位于 `rookie-alt/spatial-meta-ce` 的 `experiment/k0-balanced-meta-20261217` 分支。分支以 `main` 的 `1ee6b7383940341edc66757f672c0fbbf86358e4` 为基线。发布 PR 为 [#3](https://github.com/rookie-alt/spatial-meta-ce/pull/3)，保持开放，未合并。

## 仓库路径

| 内容 | 仓库路径 |
|---|---|
| 正式 K0 结果报告 | [`实验文档/129-K0元训练改进实验报告.md`](129-K0元训练改进实验报告.md) |
| 冻结实验协议 | [`scripts/k0_balanced_meta_20261216/protocol.md`](../scripts/k0_balanced_meta_20261216/protocol.md) |
| 源选择与目标审计材料 | [`实验文档/results/k0-balanced-meta-20261217/`](results/k0-balanced-meta-20261217/) |
| 代码包说明及测试日志 | [`scripts/k0_balanced_meta_20261216/README.md`](../scripts/k0_balanced_meta_20261216/README.md) |

报告、协议、审计 JSON 和测试输出可以在仓库中阅读。全量逐查询 CSV、支持集明细、checkpoint、特征缓存、NPZ 和大型 `target_plan.json` 未纳入本次 GitHub 归档。`evidence-files.sha256` 是服务器/本地原始证据快照，含未提交文件名；当前随附材料的哈希清单为 `git-archive-files.sha256`。

## 结果摘要

源验证集选出的候选为 `SO-lambda1`、seed 42、step 3000。K0 四库等权 macro unique-query logQ95 为 3.64689，fresh-Adam ERM-control 为 3.97012。新候选在 `stats`、`genome`、`ergastf1` 优于 ERM-control，在 `imdb` 略差。K0 四库均落后于 PRICE。补充 K100 中，`ergastf1` 优于 PRICE，`stats` 落后。目标库均在历史工作中观察过，因此结论属于冻结端点上的探索性评估。

## 原始归档提交记录

| 阶段 | 提交 |
|---|---|
| 源码与测试归档 | `228b64c3cdc17532116bec3d849bfef757c58bcd` |
| 精简审计证据归档 | `1fbf0ceabfec717ad63a764dd75e164604b99552` |
| 报告和协议归档 | `0911108d963e921740df6a70634554fca190a4f1` |
| 归档范围说明 | `53dbe70c69cbf50fd62916304ab4352ce7c91c16` |
| 报告发布状态说明 | `ed782a4badad97d986e3566e1e0dbc3be85354f1` |
| README 路径更正 | `bf63a6c47d4235c9a5dc6202fcd95013981f84e5` |
| 报告和证据链接补充 | `18b9ca4bf852b8551eef330dbf53c7928413b4a9` |
| 发布状态和链接更新 | `f0e9bf2edb639f4d83719ae12edddb842a742a07` |
| 规范路径与测试记录 | `78d1ba935acafb08b54ef93344284e70bba7d1ab`、`2f90b22c97d82894da404df1b862671c9c25b29a` |
| 发布路径索引 | `5feee2c71eca5a8abd5708d2ee1c548bc00ed924` |

## 验证与限制

- server68 项目虚拟环境的完整测试共 30 项，输出已随代码目录归档，耗时 151.671 秒，全部通过。
- 独立审计重算 60 个指标单元，目标评估与审计退出码均为 0。
- 恢复调度时曾短时运行 7 个 CPU 训练任务，高于配置上限 6，所有任务最终正常完成。
- 原 manifest 字节在恢复中被重新序列化，原始字节哈希无法恢复。重建条目和修订记录已保留。
- 原始 `evidence-files.sha256` 清单包含没有提交的目标 CSV 和 `target_plan.json`，不能用于证明 Git 目录内容完整。
- P2 训练代码有已知来源溯源限制。PRICE 官方权重的训练库暴露范围与新模型不同，K100 的适应参数范围和步数也不对称。
