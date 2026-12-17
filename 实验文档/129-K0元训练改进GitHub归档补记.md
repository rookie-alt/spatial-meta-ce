# K0 元训练改进 GitHub 归档补记

本文件补充 2026-12-17 的 GitHub 发布状态与归档范围，并更正[正式结果报告](129-K0元训练改进实验结果.md)中当时的本地提交状态说明。报告原文“本地与 server68 实验目录都没有 Git 元数据”准确描述了实验执行环境，但之后已另行转入本仓库归档。

归档推送到 `rookie-alt/spatial-meta-ce` 的 `experiment/k0-balanced-meta-20261217` 分支，未合并 `main`，未创建 Pull Request。该任务分支基于 `main` 提交 `1ee6b7383940341edc66757f672c0fbbf86358e4`。

本次归档由以下提交组成：

| 提交 | SHA | 内容 |
|---|---|---|
| 源码归档 | `228b64c3cdc17532116bec3d849bfef757c58bcd` | 14 个脚本、测试、manifest 与协议文件，逐文件 SHA256 和 Git blob SHA1 已回读核对 |
| 精简证据 | `1fbf0ceabfec717ad63a764dd75e164604b99552` | 17 份 selection/audit/运行回执与恢复说明文件，逐文件 Git blob SHA1 已回读核对 |
| 报告与主协议 | `0911108d963e921740df6a70634554fca190a4f1` | K0 完整目标结果表和执行协议 |

`README.md` 说明如何解读这些归档，并列出未纳入 Git 的逐查询结果、checkpoint、缓存和大体积计划文件。`evidence-files.sha256` 是服务器原始证据目录快照索引，包含若干未纳入 Git 的文件名，不应当作当前 Git 文件清单。

归档内容记录 K0 指标结论为源选中的元训练模型在 `stats`、`genome`、`ergastf1` 三个 K0 端点优于 ERM-control、`imdb` 略差；四库宏平均 logQ95 为 3.64689，ERM-control 为 3.97012。K0 四库均未超过 PRICE。补充 K100 的 `ergastf1` 端点超过 PRICE。所有结论均为曾在历史工作中观察过的固定端点上的探索性结果。
