# K0 元训练改进 GitHub 归档补记

本文件补充 2026-12-17 的 GitHub 发布状态、提交记录和仓库内规范路径。原实验目录不带 Git 元数据，GitHub 归档是之后单独完成的副本。

归档推送到 `rookie-alt/spatial-meta-ce` 的 `experiment/k0-balanced-meta-20261217` 分支，未合并 `main`。该任务分支从 `main` 提交 `1ee6b7383940341edc66757f672c0fbbf86358e4` 创建。当前开放的 Pull Request 是 [#3](https://github.com/rookie-alt/spatial-meta-ce/pull/3)。

## 仓库路径

| 内容 | 仓库路径 |
|---|---|
| 最终 K0 结果报告 | [`实验文档/129-K0元训练改进实验报告.md`](129-K0元训练改进实验报告.md) |
| 冻结实验协议 | [`scripts/k0_balanced_meta_20261216/protocol.md`](../scripts/k0_balanced_meta_20261216/protocol.md) |
| 源选择与目标审计 JSON | [`实验文档/results/k0-balanced-meta-20261217/`](results/k0-balanced-meta-20261217/) |
| 代码包说明 | [`scripts/k0_balanced_meta_20261216/README.md`](../scripts/k0_balanced_meta_20261216/README.md) |

结果报告中的 PRICE 同人口逐查询对照、K0/K100 全行预测及大型 `target_plan.json` 保存在本地/服务器评估目录，本次没有提交到 GitHub。仓库内以结果表、冻结协议和 17 份精简证据为准。

## 本次归档提交

| 提交 | SHA | 内容 |
|---|---|---|
| 源码归档 | `228b64c3cdc17532116bec3d849bfef757c58bcd` | 14 个脚本、测试、manifest 与协议文件。逐文件 SHA256 和 Git blob SHA1 已回读核对。 |
| 精简证据 | `1fbf0ceabfec717ad63a764dd75e164604b99552` | 17 份 selection/audit/运行回执与恢复记录文件。逐文件 Git blob SHA1 已回读核对。 |
| 报告与主协议 | `0911108d963e921740df6a70634554fca190a4f1` | K0 完整目标结果表和实验协议。 |
| 归档说明 | `53dbe70c69cbf50fd62916304ab4352ce7c91c16` | 说明代码与证据的发布边界及限制。 |
| 路径与状态更正 | `bf63a6c47d4235c9a5dc6202fcd95013981f84e5` | 修复 README 相对链接并更新报告与索引位置。 |
| 报告文字修正 | `ed782a4badad97d986e3566e1e0dbc3be85354f1` | 更正 ERM-lambda1 的 K0 胜 ERM-control 库数为 2/4。 |
| 报告发布状态 | `f0e9bf2edb639f4d83719ae12edddb842a742a07` | 更新报告为 GitHub 已归档。 |
| 报告路径和最终测试记录 | `2f90b22c97d82894da404df1b862671c9c25b29a` | 修正仓库内报告链接，记录 server68 最终 30 项测试结果。 |

## 结果摘要

源验证集选中的元训练配置为 `SO-lambda1`、seed 42、step 3000。K0 四库等权 macro unique-query logQ95 为 3.64689，fresh-Adam ERM-control 为 3.97012。新模型在 `stats`、`genome`、`ergastf1` 胜 ERM-control，在 `imdb` 略差。K0 四库仍均落后 PRICE。补充 K100 的 `ergastf1` 端点优于 PRICE，`stats` K100 落后 PRICE。目标库均曾在历史研究中使用，因此结论属于冻结端点上的探索性评估。

## 保留的限制

- 恢复调度时曾短时并行运行 7 个 CPU 训练进程，高于配置上限 6。所有训练最终正常完成。
- 原 manifest 字节在恢复过程中被重新序列化。原始字节哈希无法恢复，重建条目和修订记录已随证据归档。
- `evidence-files.sha256` 是服务器原始证据目录的快照索引，列出了部分未提交文件，因此不能用作 Git 目录的完整清单。
- 没有提交全量目标预测 CSV、support 明细、checkpoint、cache、NPZ 和大型 `target_plan.json`。精简 evidence 不是完整独立重跑包。
- P2 训练代码有既知来源溯源缺口，故结果审计确认的是冻结产物和评估过程。
- PRICE 的官方权重训练库暴露范围与新模型不同。K100 的更新范围和步数也不对称，不能解释为匹配预算消融。
