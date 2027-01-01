# 部署与 Smoke Test（SIV-Bench Full，官方协议）

## 1. SSH MCP 配置位置与修改方法
- Claude Code 的注册信息在 `C:\Users\86150\.claude.json` 的 `mcpServers` → `lab-server-mcp` 下，类型为 stdio，启动程序是
  `C:\Users\86150\Documents\Codex\2026-10-25\windows-python-mcp-server-lab-server\outputs\lab-server-mcp\.venv\Scripts\lab-server-mcp.exe`，没有 args，也没有 env。
- **允许访问的路径写死在源码里，没有配置项可以改**（源码目录 `...\lab-server-mcp\src\lab_server_mcp\`）：
  - `ssh.py:14`：`WORKSPACE = "/store/gaoshuxuan"`，被 `server.py` 用于 `list_workspace` 和 cwd 校验。
  - `remote_worker.py:17`：`ROOT = "/store/gaoshuxuan"`。所有路径都经过 `workspace_parts`（第 38 行）、`canonical_path`（第 65–67 行的 realpath/commonpath 检查）和 `_open_dir`（第 73–76 行）校验；第 456–458 行的 git 仓库检查也依赖它。`remote_worker.py` 由 `bridge.py:13` 读入后发送到服务器执行，所以改本地文件即可生效。
  - `tests/test_server.py`：第 49、69–79 行的测试用例写死了这个根路径。
- 修改方法（由你决定并操作）：
  - 推荐做法：把单一根目录改为白名单，例如 `ROOTS = ("/store/gaoshuxuan", "/dataset-2089190307977498624/gaoshuxuan")`。`workspace_parts`、`canonical_path`、`_open_dir` 和 git 检查都改为“属于其中任一根目录”。`WORKSPACE` 同步改为列表。
  - 最小改动：把两处常量都改成 `/dataset-2089190307977498624/gaoshuxuan`，但这样就访问不到 `/store`。
  - 修改后需要：如果是 editable 安装可以跳过，否则在 `.venv` 中重新 `pip install .`；运行 `pytest tests`，并按新根目录更新用例；运行 `scripts/verify_bridge.py`（第 15 行的 `ROOT` 也要改）；最后重启 Claude Code，让 MCP 重新加载。
- 注意：本轮查询期间服务器 SSH（10.208.57.207:2222）出现过两次 `Connection aborted`，后续操作前请先确认连接正常。

## 2. 部署（手动复制，没有大文件）
把本地 `D:\rsi_mvp\sivbench_full_eval\` 整个目录（约 90 KB）复制到 `/dataset-2089190307977498624/gaoshuxuan/sivbench_full_eval/`，然后在服务器上执行：
```bash
export SIVFULL_ROOT=/dataset-2089190307977498624/gaoshuxuan/sivbench_full_eval
cd $SIVFULL_ROOT && sha256sum -c SHA256SUMS
```

## 3. 确定 IntentBench Base/SFT 对照实验的实际配置（不从旧脚本推断）
从刚完成的 IntentBench 对照实验中各取一个 `launch_shard_*.sh`，以下 4 项必须与它一致。launcher 会检查前两项，不一致就退出；后两项写入 `provenance.txt`。
```bash
export REF_LAUNCH_BASE=<Base 对照实验的 launch_shard_0.sh>
export REF_LAUNCH_SFT=<SFT 对照实验的 launch_shard_0.sh>
grep -E '^source|python -u|--model' "$REF_LAUNCH_BASE" "$REF_LAUNCH_SFT"
export PY_ENV=<上面 source 的 env 目录>
export COMMON_DIR=<上面 python -u 脚本所在目录，需包含 qwen25_benchmark_common.py>
export BASE_MODEL=<Base 的 --model>
export SFT_MODEL=<SFT 的 --model>
```
`/store` 下我能看到的只有 lab650 的旧启动脚本，不能确认它就是这次对照实验用的，所以这里不预填任何值。

## 4. 按服务器上实际存在的视频生成 manifest，确认分母
```bash
source "$PY_ENV/bin/activate"
python $SIVFULL_ROOT/tools/build_manifest.py --data-root /store/gaoshuxuan/datasets/SIV-Bench \
  --out $SIVFULL_ROOT/manifest/sivfull_manifest.json
```
预期结果（按 HF 文件清单离线计算）：`n_rows=8728`、`n_missing_video_qa=481`、**`n_evaluable_qa=8247`、`n_evaluable_videos=1051`**，`tsv_sha256=10f803e3…`。实际数字以服务器输出为准。如果与预期不同，先停下来核对，再进行下一步。

## 5. 离线测试（服务器上，不用 GPU）
```bash
python - <<'EOF' > $SIVFULL_ROOT/manifest/origin_files.json
import json,os; R='/store/gaoshuxuan/datasets/SIV-Bench'
print(json.dumps(['origin/'+os.path.relpath(os.path.join(d,f),R+'/origin') for d,_,fs in os.walk(R+'/origin') for f in fs]))
EOF
python -X utf8 $SIVFULL_ROOT/tests/test_offline.py /store/gaoshuxuan/datasets/SIV-Bench/SIV-Bench-QA.tsv \
  $SIVFULL_ROOT/manifest/origin_files.json $SIVFULL_ROOT/official_ref       # 预期 RESULT: ALL PASS
```

## 6. Smoke Test（取 manifest 前 8 个视频，约 40 题，含 14 选 1 的关系题；单卡；Base 和 SFT 各跑一次）
```bash
REF_LAUNCH=$REF_LAUNCH_BASE GPUS=0 bash $SIVFULL_ROOT/tools/launch_sivfull.sh smoke_base_u8 "$BASE_MODEL" 8
# Base 跑完后：
REF_LAUNCH=$REF_LAUNCH_SFT  GPUS=0 bash $SIVFULL_ROOT/tools/launch_sivfull.sh smoke_sft_u8  "$SFT_MODEL" 8
python $SIVFULL_ROOT/tools/score_sivfull.py --manifest $SIVFULL_ROOT/manifest/sivfull_manifest.json \
  --out $SIVFULL_ROOT/results/smoke_compare.json --per-question $SIVFULL_ROOT/results/smoke_compare.jsonl \
  $SIVFULL_ROOT/results/smoke_base_u8 $SIVFULL_ROOT/results/smoke_sft_u8
```
通过标准：
- 日志中出现 `patched N layers`，`errors.jsonl` 为空，`shard_0.exitcode` 为 0。
- 每条记录满足：`nframes == 16`（视频不足 16 帧时按规则取较小值）、`hit_max_new_tokens == false`、`new_tokens` 明显小于 `max_new_tokens`。
- `raw_output` 是 `1. … 2. …` 格式，行数等于该视频的题数。
- `smoke_compare.json`：两个 run 的 `official_skipped` 接近 0；Official 和 Corrected 的 strict 分母相同；Corrected ≥ Official 的情况只出现在重复题上。
- 如果 `generate` 不接受 `thinker_eos_token_id` / `thinker_pad_token_id`，日志会报 TypeError。此时改为在 `generation_config` 中设置这两项，然后用**新的 tag** 重新跑 smoke。

全部通过后再跑全量：tag 改为 `siv_full_official_base` 和 `siv_full_official_sft`，去掉 `GPUS=0` 和最后的 `8`。
