# K0 Balanced Meta Experiment Code Archive

This directory stores the code, tests, manifest, execution protocol, and complete server test log for the K0 balanced-meta experiment. It is **not a standalone training package**. Training and evaluation depend on external frozen task inventories, features, checkpoints, and protocol specifications kept on the experiment server.

## Frozen procedure

- The experiment used four second-order meta-training arms, paired over seeds 42, 43, and 44, plus a fresh-Adam ERM control.
- Each meta arm was selected independently from nine source-validation candidates, covering three seeds and checkpoints at steps 2000, 3000, and 4000.
- The final source-selected meta checkpoint was seed 42, `SO-lambda1`, step 3000. The ERM-control checkpoint was seed 44, step 3000.
- Source selection used only the frozen source validation databases. Target data was read only after `selection.json` was sealed.
- Primary metric is unique-query logQ95. Lower is better. All-rows and logMAE are separate secondary metrics.

## Report and evidence

- Final results and comparison to PRICE are in the [K0 meta-training report](../../实验文档/129-K0元训练改进实验报告.md).
- Frozen training and evaluation protocol is in [protocol.md](protocol.md).
- Source selection, target audit, execution receipts, recovery records, and archive indexes are in [精简结果与审计证据](../../实验文档/results/k0-balanced-meta-20261217/).
- The full server68 test output is archived as [server-tests.txt](server-tests.txt). It records 30 passing tests and a duration of 151.671 seconds.
- Large target plan, full per-query prediction CSVs, checkpoints, feature caches, and PRICE prediction CSVs remain in the local/server evidence directory and are intentionally omitted from Git.

## Validation and limits

- Final server68 project virtual environment test suite passed 30 tests, including training-gradient, source-selection, target-protocol, audit, and scheduler tests.
- The independent target audit recomputed 60 method/database/endpoint/population metric cells. Target evaluation and audit exit codes were both zero.
- One recovery batch temporarily exceeded its configured CPU concurrency of six and reached seven concurrent runs. All training runs completed with zero exit codes.
- During recovery, the original `manifest.json` was reserialized. Its original byte-for-byte hash cannot be restored. The initially reconstructed inventory and recovery-manifest history are included in the archived evidence. Do not claim that every run is bound to one original raw manifest byte sequence.
- PRICE's official weights were trained on 26 source databases, including this project's former source-validation databases. Data exposure differs from the new model's 23-training/3-validation design.
- For K100, PRICE used five full-parameter updates while the new meta model used 100 prediction-head updates. This is not a matched update-budget ablation.
- All target databases had been observed in prior work. Results are an exploratory evaluation on frozen endpoints, not a blind confirmation.

See the top-level result report for metric tables and interpretation.
