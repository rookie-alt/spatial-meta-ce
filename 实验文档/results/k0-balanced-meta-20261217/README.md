# K0 结果证据归档

本目录保存本次 K0 元训练改进实验的精简源侧选择、目标审计、运行回执、恢复记录和证据索引。源选择、目标评估和审计的关键 JSON 与日志随仓库归档。各文件的发布范围由本目录清单说明。

## 内容边界

- `selection.json`、`selection-seal.json` 和源候选哈希确认源验证集选择在目标评估前冻结。
- `audit.json` 和评估退出记录覆盖四目标库 K0 与两个 K100 端点。独立审计重算 60 个方法/数据库/端点/人口指标单元。
- `launch.json` 是并行训练的总完成清单。恢复批次、manifest 重新序列化和 7 个 CPU 进程短时超过上限 6 的情况均保留在相应恢复记录。
- `evidence-files.sha256` 是实验服务器/本地目录下原始证据文件快照，包含未纳入 Git 的逐查询 CSV 名称及 `target_plan.json`，**不是当前 Git 目录的文件清单**。`evidence-files.sha256.legacy-pointer.json` 记录其原始快照哈希。
- `git-archive-files.sha256` 为本次归档中随附证据材料的 SHA256 清单，不包含本目录 README、最终索引或清单自身。
- 为控制体积和数据边界，逐查询预测 CSV、支持集明细、checkpoint、NPZ、缓存和大型 target plan 不在本目录。提交的 JSON 不是这些缺失文件的替代品，也不构成完整独立重跑包。
- 原始 manifest 字节因运行期间被重新序列化而无法恢复。保留了初始条目重建、恢复版清单及修订历史，不宣称所有旧 run 都绑定于同一原始 manifest 字节序列。

详细数值和 PRICE 对比见[正式实验报告](../../129-K0元训练改进实验报告.md)。完整 server68 测试日志见 `scripts/k0_balanced_meta_20261216/server-tests.txt`。
