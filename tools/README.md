# tools/ 索引

最后整理：2026-11-29。

- 脚本通过 `ROOT = Path(__file__).resolve().parents[1]` 定位项目根目录，**必须留在 `tools/` 下**，不要移动。
- 在项目根目录 `D:\rsi_mvp` 运行，例如 `python tools/tqa_pilot.py select`。
- 标注「付费」的脚本会调用 Gemini 网关，多数需要 `--approved` 并受配置里的 budget 限制。其余脚本离线运行。
- 核心库在 `src/rsi_mvp/`，入口是 `python -m rsi_mvp {estimate,check-api,run,report}`，默认配置 `configs/mvp.yaml`。

## 当前主线：定向检索 + QA（TQA）

| 脚本 | 配置 | 类型 | 用途 |
|---|---|---|---|
| `tqa_pilot.py` | `configs/tqa_pilot_v1.yaml` | 付费 | 子命令 `select / annotate / rank / cards / generate / verify / score / selftest`。Pilot 与 scale batch 都用它 |
| `tqa_review/build_data.py` + `tqa_review/server.py` | — | 离线 | QA 人工评审站点（端口 8774） |

## 实验脚本（历史，保留用于复现）

| 脚本 | 配置 / 输出 | 类型 | 用途 |
|---|---|---|---|
| `rsi_v1_batch1.py` | `rsi_v1_batch1.yaml` | 付费 | RSI V1 Batch 1 QA 合成 |
| `synth_targeted.py` | `synth_targeted_v1.yaml` | 付费 | 缺陷定向 QA 合成 MVP |
| `teacher_diagnosis_pilot.py` | `teacher_diagnosis_pilot.yaml` | 付费 | Teacher 诊断 pilot |
| `teacher_diagnosis_v2.py` | `teacher_diagnosis_v2.yaml` | 付费 | 两阶段诊断（被 neon / gdqa / k5 复用，库角色） |
| `teacher_diagnosis_neon.py` | `teacher_diagnosis_neon.yaml` | 付费 | neon 全量诊断 |
| `gdqa_pilot.py` | `gdqa_pilot_v1.yaml` | 付费 | Global QA pilot（被 local_m2 / smqa 复用，库角色） |
| `local_m2.py` | `local_m2_v1.yaml` | 付费 | Local M2 pilot |
| `smqa_v1.py` | `smqa_v1.yaml` | 付费 | Social-mind QA V1 |
| `local_k5.py` | `local_k5.yaml` | 付费 | K=5 本地检索 |
| `badcase_zh_translate.py` | → `outputs/badcase_review_zh_v1` | 付费 | 30 个 bad case 中文翻译 |
| `local_k5_recall.py` / `local_k5_recall_r2.py` / `local_k5_overlap.py` / `local_k5_write.py` | → `outputs/local_k5_v1` | 离线 | K5 召回、重叠检查、交付物生成 |
| `leak_check_v1.py` / `leak_check_fg.py` / `leak_validate_fp.py` | → `outputs/rsi_v1_leakcheck` | 离线 | 视频泄漏检查（指纹 / 前景） |
| `neon_badcase_report.py` | ← `outputs/teacher_diagnosis_neon_v1` | 离线 | 生成 bad case 分析报告 |
| `summarize_teacher_pilot.py` | ← `outputs/teacher_diagnosis_pilot_v1` | 离线 | pilot 汇总 |
| `ingest_intentbench.py` / `screen_muma_candidates.py` / `match_capability_videos.py` | → `outputs/muma_*.json`、`intentbench_defects_*` | 离线 | 早期数据导入与候选视频筛选 |
| `review_frames.py` | → `reports/review_840*` | 离线 | 抽帧 / 裁剪审阅辅助 |
| `badcase_zh_asr.py` | → `outputs/badcase_review_zh_v1` | 离线 | 本地 ASR，**必须用** `.venvs/asr/Scripts/python -I tools/badcase_zh_asr.py` |

## 人工评审站点（本地，无 API）

| 入口 | 端口 | 数据 |
|---|---|---|
| `review_server.py`（+ `build_review_pack.py`、`review_page_template.html`） | 8765 | `outputs/human_review_v1` |
| `batch1_review_server.py`（或双击 `start_batch1_review.bat`；数据由 `build_batch1_review.py` 生成，页面 `batch1_review.html`） | 8770 | `outputs/rsi_v1_batch1/human_review` |
| `badcase_review_zh/server.py`（数据由 `build_data.py` 生成） | 8773 | `outputs/badcase_review_zh_v1` |
| `tqa_review/server.py` | 8774 | `outputs/tqa_pilot_v1` |
| `node tools/reference_review_server.js`（数据 `build_reference_review.js`，页面 `reference_review.html` + `reference_review_client.js`） | 见脚本 | `outputs/reference_review_v1` |

## 相关目录

- `sivbench_full_eval/`、`sivbench_hard_eval/`：SIV-Bench 评测工具，各自有 `README_zh.md`。
- `_scripts/`：SIV-Bench 一次性审计脚本（`siv_tsv_check.py`、`hard_audit.py`）。

## tqa_review calibration site (2026-11-29)
- `tqa_review/build_calib.py`: samples 40 calibration items (strict 8 / standard 12 / shortcut-rejected 12 / other-rejected 8, one per dialogue) -> `outputs/tqa_calib_v1/calib_items.json`, `sample_manifest.json`. Refuses to rebuild once reviews exist.
- `tqa_review/server_calib.py` (+ `calib.html/js/css`): three-stage review on port 8775; reviews -> `outputs/tqa_calib_v1/reviews.jsonl`, drafts -> `drafts.json`. Automatic results and hidden fields are revealed only after all 40 items finish stage 3.
- `tqa_review/test_calib.py`: offline end-to-end test on a temp copy.
- The old `server.py` / `outputs/tqa_pilot_v1/human_qa_review.jsonl` are unchanged.
