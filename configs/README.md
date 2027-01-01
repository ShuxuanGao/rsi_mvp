# configs/ 索引

最后整理：2026-11-29。本目录所有配置均保留，历史配置**不是**无用配置，复现对应实验时需要。

## 读取方式

- `tools/*.py` 大多把配置路径**写死**在代码里（例如 `tools/tqa_pilot.py` 固定读 `configs/tqa_pilot_v1.yaml`），不接受 `--config` 参数。改文件名会破坏入口。
- prompt / schema 通过裸名引用，例如 `{name: k5_signature_v1, schema: k5_signature_v1}`，由 `paths.prompts` / `paths.schemas` 解析到 `prompts/` 和 `schemas/`。
- API key 与 base URL 只从环境变量读取，配置文件里没有密钥。

## 当前在用

| 配置 | 读取方 | 输出目录 | 说明 |
|---|---|---|---|
| `tqa_pilot_v1.yaml` | `tools/tqa_pilot.py` | `outputs/tqa_pilot_v1` | 定向检索 + QA pilot。**2026-11-29 已从 `tqa_pilot_v1.pilot_backup.yaml` 恢复为 Pilot 原始参数**（60 标注、group 6、$4） |
| `tqa_pilot_v1.pilot_backup.yaml` | 无代码读取 | — | Pilot 原始参数的备份，与当前 `tqa_pilot_v1.yaml` 内容相同 |
| `tqa_scale_v1.yaml` | 无代码读取（计划/约束说明） | `outputs/tqa_scale_v1` | RLVR scale-up 规则：每批 $10、总 $30、≥100 valid 停止。Batch 01 实际是临时改写 `tqa_pilot_v1.yaml` 运行的，见下文 |
| `pricing_gemini.yaml` | `src/rsi_mvp/cost.py` 等 | — | 官方价格表，费用审计依赖 |

### Batch 01 实际运行参数

Batch 01 运行时 `tqa_pilot_v1.yaml` 被临时改为 n_annotate 90、group_size 14、seed 20261201、预算 $10、`output_dir: outputs/tqa_scale_v1/batch_01`。该版本备份在项目外：
`D:\rsi_mvp_archive\20261129\config_backup\tqa_pilot_v1.batch01_temp.yaml`（md5 4189ce8e…）。
注意：`tqa_scale_v1.yaml` 里写的 `group_size: 15` 与 Batch 01 实际使用的 14 不同，以备份文件为准。

## 历史实验配置（保留，用于复现）

| 配置 | 读取方 | 输出目录 | 实验 |
|---|---|---|---|
| `mvp.yaml` | `python -m rsi_mvp`（`src/rsi_mvp/cli.py` 默认配置） | `outputs/<run_name>_…` | MVP round 1/2 主 Pipeline |
| `round2_prepared.yaml` | `python -m rsi_mvp --config …`；被 `teacher_diagnosis_pilot.yaml` 引用 | `outputs/` | Round 2 准备配置（parser v2） |
| `rsi_v1_batch1.yaml` | `tools/rsi_v1_batch1.py` | `outputs/rsi_v1_batch1` | RSI V1 Batch 1（11-20） |
| `synth_targeted_v1.yaml` | `tools/synth_targeted.py` | `outputs/synth_targeted_v1` | 缺陷定向 QA 合成 MVP（11-17） |
| `teacher_diagnosis_pilot.yaml` | `tools/teacher_diagnosis_pilot.py` | `outputs/teacher_diagnosis_pilot_v1` | Teacher 诊断 pilot |
| `teacher_diagnosis_v2.yaml` | `tools/teacher_diagnosis_v2.py` | `outputs/teacher_diagnosis_pilot_v2_blind` 等；共享缓存 `teacher_cache_v2`、`teacher_media_cache_v2` | 两阶段诊断 v2 |
| `teacher_diagnosis_neon.yaml` | `tools/teacher_diagnosis_neon.py` | `outputs/teacher_diagnosis_neon_*`；缓存 `teacher_cache_neon_v1` | gemini-4-neon 全量诊断（11-23）。网关已下线 neon |
| `local_k5.yaml` | `tools/local_k5.py` | `outputs/local_k5_v1` | K=5 本地检索（11-24） |
| `gdqa_pilot_v1.yaml` | `tools/gdqa_pilot.py` | `outputs/gdqa_pilot_v1` | Task A Global QA pilot |
| `local_m2_v1.yaml` | `tools/local_m2.py` | `outputs/local_m2_v1` | Local M2 pilot（11-28） |
| `smqa_v1.yaml` | `tools/smqa_v1.py` | `outputs/smqa_v1` | Social-mind QA V1（11-28） |

## 维护约定

- 临时改参数前先备份，结束后恢复，并在本文件记录。
- 新实验用新文件名（`<实验>_v<N>.yaml`），不要覆盖旧配置。
