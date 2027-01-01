# RSI 多模态社会心智 RL 训练方案 v1

日期：2026-11-30　模型：Qwen3-Omni-30B-A3B-Instruct（仅 Thinker）　硬件：目标 4×H100 80GB（**未能验证**，见 §0）
本报告为调研与方案，未启动 GPU 训练。任务 B 本身未调用付费 API；任务 A（Batch 2 剩余核验）按用户要求调用了 Gemini 网关，费用见附录 A。

## 0. 证据等级与边界

- **[V] 已验证**：调研中直接读到论文原文 / 官方代码 / 官方脚本。
- **[R] 报告值**：论文自己的实验结论，未复现。
- **[I] 推断 / 设想**：我们的判断，尚待实验验证。
- 来源：三个子调研（算法与 verl 代码、verl-omni 与 Qwen3-Omni 栈、视频/ToM RL 文献）。其中 arXiv 2608.* 编号（社会 AVQA 批评、AffectOmni）晚于我的知识范围，调研者说可解析，但**无独立佐证**，引用时降权。
- **环境限制**：lab-server MCP 对 10.208.57.207:2222 SSH 超时，**4×H100 的实际驱动/CUDA/显存/磁盘未验证**。verl-omni 要求 CUDA≥13.0 且驱动 580+（或 535+ 加 cuda-compat），这是上机前第一项检查。
- 调研者未读到的部分：verl 的 `ray_trainer.py` / `dapo_ray_trainer.py` 源码（filter_groups 行为来自文档与 yaml）；verl-omni 的 dataset、trainer 与 vLLM-Omni 视频+音频代码路径；reward manager 的参数顺序（仅见 `choice_reward.py` 的 `compute_score(solution_str, ground_truth, **kwargs)`）。

## 1. 结论先行

| 项 | 推荐 |
|---|---|
| 框架 | **verl-omni**（`verl-project/verl-omni`，v0.3.0，2026-10-22）。主线 verl 无 Qwen-Omni 模型补丁（`verl/models/transformers/` 仅 qwen2_vl/qwen3_vl 等），issue #5281 仍开放 [V] |
| 算法 | **GSPO（`loss_mode=gspo`）+ group-relative 优势（`adv_estimator=grpo`）+ LoRA**，RLVR 式规则奖励 |
| 数据处理 | 借用 DAPO 的 **dynamic sampling 思想**，但在数据构建阶段离线完成（小数据集上在线过滤太浪费） |
| 起点 | **先直接从 Instruct 做 RL**（MVP），SFT 仅作对照臂；不建议 SFT 作为默认前置 |
| 最大风险 | 不是算法，而是 (a) question-only 捷径、(b) verl-omni 对视频+音频训练路径的成熟度、(c) 4×H100 上 LoRA 能否装下视频 token |

## 2. 算法比较（PPO / GRPO / GSPO / DAPO / RLVR）

RLVR 不是优化器，而是**奖励范式**（用可验证函数代替奖励模型：Tulu 3 arXiv 2411.15124、DeepSeek-R1 arXiv 2501.12948）[V]。其余四个是优化器，可与 RLVR 组合。

| | 核心 | 是否需 critic / ref | 对本任务的适用性 | 来源 |
|---|---|---|---|---|
| PPO | 裁剪代理目标 + GAE | 需 critic（与策略同量级）；KL 需 ref | **不推荐**：30B MoE 加 critic 内存翻倍；0/1 稀疏奖励下 critic 噪声大 [I] | arXiv 1707.06347；DeepSeekMath 对 critic 的批评 [V] |
| GRPO | 组内标准化优势 `(R-mean)/std`，token 级比率，`1/|o|` 长度归一，k3 KL | 无 critic；β>0 时需 ref | 最简单；但 **MoE 上有路由漂移不稳定的实证**：R3 论文 Qwen3-30B-A3B 上 GRPO 在 step 120 崩溃（mini_step=8），avg 48.84 vs GSPO 66.76 [R] | arXiv 2402.03300；2510.11370 |
| Dr.GRPO | 去掉 `std` 与 `1/|o|` 偏置 | 同 GRPO | 小数据集上 std 归一会放大近乎全对/全错题的权重 [V 论文论点]；verl 中对应 `norm_adv_by_std_in_grpo=False` [V 代码] | arXiv 2503.20783 |
| DAPO | clip-higher(0.2/0.28)、dynamic sampling、token-mean 损失、overlong 软惩罚、去 KL | 无 critic / 无 ref | clip-higher 与去 KL 便宜可用；overlong 在短答案下无意义；**在线 dynamic sampling 在 ~100–300 题的小集合上会过滤掉大量组并可能 ValueError**（recipe `max_num_gen_batches=10`）[I] | arXiv 2503.14476；verl-recipe `dapo/` |
| GSPO | 序列级比率 `(π/π_old)^(1/|y|)`，极紧裁剪（3e-4/4e-4） | 无 critic；示例不用 ref/KL | **MoE 首选**：Qwen 论文称无需 Routing Replay，且 **Qwen3-Omni 自身后训练第三阶段用的就是 GSPO**（arXiv 2509.17765）[R/V]；verl-omni 对 Qwen3-Omni 的官方脚本全部是 GSPO [V] | arXiv 2507.18071 |

补充判断：
- R3 论文认为 MoE 不稳的主因是**训练/推理引擎路由不一致**，与 Qwen 自己的解释（更新后路由变化）不完全相同；GSPO+R3 仍略好于 GSPO（69.00 vs 66.76）。这些都是**纯文本数学**结果，**没有任何来源在多模态/Omni MoE 上比较过 GRPO 与 GSPO** [I]。
- 短回答场景下，GSPO 的长度归一优势缩小（序列比率接近 token 比率），主要收益变成紧裁剪带来的稳定性 [I]。
- **不确定 FSDP 引擎是否支持 router replay**（只在 Megatron/VeOmni 配置里见到 `router_replay` 键）[未验证]。

**推荐 = GSPO。** 理由：(1) 模型是 MoE；(2) 官方 verl-omni 针对该模型只提供 GSPO 路径，其他算法等于自己趟路；(3) 与 Qwen3-Omni 原训练一致，分布漂移最小；(4) 无 critic，显存可控。GRPO 作为消融臂（同框架只改 `loss_mode=vanilla`），DAPO 仅取 clip-higher 作为备选超参。

## 3. 可运行栈（verl-omni）

已验证事实 [V，来自 README/脚本/pyproject]：
- verl-omni 支持表含 "Qwen3-Omni-Thinker"（Text/Image/Video/Audio），算法 DPO、GSPO、OPD、DAPO(Phase 1, LoRA)；Actor 用 FSDP2，rollout 用 vLLM-Omni。
- 固定版本：Python≥3.11，CUDA≥13.0，`vllm==0.33.0`，vllm-omni 与 verl 固定到指定 commit，`transformers>=5.16.1,<5.20.0`，`peft>=0.22.0`，`qwen-omni-utils>=0.0.9`，torch 2.14.0+cu130；必须用 `uv`，flash-attn2 需源码编译；有 `docker/Dockerfile.cuda`。
- 脚本目录 `examples/gspo_trainer/qwen3_omni/`：
  - `run_qwen3_omni_thinker_gspo_lora_v1.sh`：文本，**4×H800 80GB**，LoRA r=32；
  - `..._lora_avqa_v1.sh`：图像+音频，4 卡 LoRA；README 性能表在 4×H800 上 AVQA 峰值约 46GB、MMK12 约 59GB（`release/v0.2.0` 分支）；
  - `..._npu_nextqa_v1.sh`：视频+独立音轨，全参，但只针对 16×64GB 昇腾 NPU；
  - Megatron AVQA video 脚本：实验性，README 称"不能从当前公开 pin 复现"，且在 8×H200 上跑。
- 奖励接口：`reward.reward_manager.source=register`、`name=naive`、`reward.custom_reward_function.path/name`；`choice_reward.py` 签名 `compute_score(solution_str, ground_truth, **kwargs)`，抽取首个 `<answer>X</answer>`。
- 数据 schema（`data_process/nextqa.py`）：`data_source, prompt[{system,user}], videos[{video,fps,min_pixels,max_pixels,max_frames}], ability, reward_model{style:rule, ground_truth:"<answer>C</answer>"}, extra_info{...}`；媒体放 parquet 外，绝对路径须在所有 Ray worker 上一致。

**关键缺口（必须在 MVP 第 0 步确认）**：
1. **没有任何已记录的"视频+音频"GPU（FSDP-LoRA）运行**；视频配方只有 NPU 全参。
2. **交错 `use_audio_in_video=true` 不是受支持的训练路径**（PR #547 未合并，PR #305 记录崩溃，workaround `mm_processor_cache_gb=0`；vLLM issue #50142）。支持路径是视频帧与音轨**分开**传入，`use_audio_in_video=false`。→ 训练/评测输入形式要一致，否则有 train/test 不匹配 [I]。
3. 全参 RL 在 4×80GB 上**无任何文档**；权重约 60GB BF16，Adam 状态需大量主机内存 [I]。**只做 LoRA**。
4. Qwen3-Omni README：纯 HF 推理 Thinking 版 15 秒视频需 ~68.7GB（含长视频更多）；训练需严控 `max_frames`、分辨率 [V 表格]。
5. 不使用 ms-swift/EasyR1 做 RL：ms-swift 仅有 Qwen2.5-Omni GRPO 示例，且有 vLLM≥0.12 + audio-in-video 慢 10–20× 的 issue #7108；EasyR1 不支持 Omni [V]。ms-swift 仅作 SFT 备选（`examples/models/qwen3_omni/zero3.sh`）。

## 4. 训练数据

现状（Batch 2 已全部定论，详见附录 A）：
- V2 管线共产出通过质检题 **117 道**（历史 29 + 新题 88；strict 74 / standard 43；覆盖 106 个对话），答案字母原始偏斜（V1 时 66% 为 A），导出时用 `export_seed=20261130` 重排选项后 A30/B28/C29/D30；去重 Jaccard>0.6 无重复。
- 注意：导出内 **44/117 题与 IntentBench 存在 n-gram 命中**（`intentbench_ngram_hits` 非空），用 IntentBench 评测前必须逐题复核或剔除；视频指纹检查为 `no_overlap_found_partial` 113 / `full` 4。
- 题目已经过：Q-only 文本盲测硬规则（`shortcut:question_options_only`）、Student 盲测（拼接视频+问题选项）、审计（答案唯一、证据、能力匹配、ToM 深度）。**这是本数据集相对 IntentBench 的核心优势**：2608.13239 指出 IntentBench 约 23% 题可仅凭文本作答、约 7% 题有问题 [R，低置信来源]。
- 导出格式（`outputs/tqa_v2/export/rlvr_train.jsonl`）当前字段：`id, media.video, prompt{question,options}, answer, labels, split, quality_tier, audit_ref, leak_check`；每题 `training_eligible=False`、`human_spot_check=not_done`，需在训练前人工翻转。

规模判断 [I]：~100 题对 RL 偏少。文献里 RL 数据量：HumanOmniV2 约 24K、Video-R1 260K、Time-R1 仅 2.5K（定位任务）、ToM-RL 3.2K。~100 题只够**流水线打通和信号检测**，不够得出可泛化结论；多 epoch 记忆风险高。建议 MVP 把 ~100 题当**开发集/冒烟集**，并继续扩量（见 §10）。

**数据划分（必须）**：训练 / 验证 / 保留测试按**视频（dialogue）**切分，不按题切；同一对话的两题不能跨集合。MVP 约 70/15/15 条按视频分。外部评测用 IntentBench（需先做泄漏检查，导出里已有 `intentbench_ngram_hits`）和 MuMA-ToM 子集。

### 推荐的 verl 数据行（改自 nextqa.py）

```json
{
 "data_source": "rsi_tqa_v2",
 "prompt": [
  {"role": "system", "content": "You watch a short sitcom clip with sound. Answer the multiple-choice question. First reason briefly inside <think></think>, then give only the option letter inside <answer></answer>."},
  {"role": "user",   "content": "<video>\n{question}\nA. {A}\nB. {B}\nC. {C}\nD. {D}"}
 ],
 "videos": [{"video": "/abs/outputs/tqa_v2/videos/xxx.mp4", "fps": 1.0, "min_pixels": 25088, "max_pixels": 100352, "max_frames": 24}],
 "audios": "<由自定义 Dataset 从音轨 16kHz 解码，照 NextQARLHFDataset>",
 "ability": "social_mind",
 "reward_model": {"style": "rule", "ground_truth": "<answer>C</answer>"},
 "extra_info": {"id":"tqa2-...","capability":"intention|belief","target_category":"T1|T2",
                "split":"train","evidence_span_s":[[12.0,15.5]],
                "p_full":0.5,"p_blind":0.0,"option_perm":"..."}
}
```
`evidence_span_s` 来自导出 audit 的 `anchor_time_s`（只在 §6 的 grounding 奖励中使用）。`p_full/p_blind` 来自 §5 的离线学生 pass@k。

## 5. 解决 question-only 捷径（本任务的主要科学风险）

证据：
- 2608.13239 [R，低置信]：LoRA 做的**无推理 SFT** 与推理方法持平或更好；仅问题 SFT 比自身基线 +15.1%；caption-only SFT 与全音视频 SFT 相当。→ 社交 MCQ 的增益大量来自可学习文本先验。
- Omni-R1（arXiv 2505.09439）[R]：音频 GRPO 的增益主要来自文本推理；纯文本微调就把 MMAU 从 65.9 提到 68.2。
- ToM-RL（arXiv 2504.01698）[R]：小模型出现"推理坍塌"，高奖励不等于真在做信念推理。
- Visionary-R1（arXiv 2505.14677）[R]：普通 reason-answer 格式下 GRPO 学到忽略图像的捷径。
- Video-R1 的 T-GRPO 对比项只检验**帧顺序**，对"对话内容决定答案"的片段较弱 [I]。

分层防线（含状态）：

| 层 | 做法 | 状态 |
|---|---|---|
| L0 数据 | Q-only 盲测硬规则 + Student 盲测（已在 V2 管线内）；选项在导出时重排 | **已实现**（本仓库） |
| L1 离线学生测量 | 用目标 Instruct 模型，在 {完整音视频, 仅文字稿, 无视频无文字稿(question-only), 仅音频, 黑屏/静音} 五种输入下各 k=8 次，估计 `p_full, p_blind`；训练集只保留 `p_full>p_blind` 且 `0<p_full<1`（HumanOmniV2 用 acc∈(0,0.75)，Long-RL 只保留中等难度） | 设想，需 GPU 推理（vLLM 推理，不含训练） |
| L2 奖励内对比 | `R = R_acc + R_fmt + α·1[p̂_real > p̂_blind]·R_acc`，其中每个 prompt 额外用 blind 输入 rollout 一小组（如 2–4 个）估计 `p̂_blind`；α≈0.2–0.3 沿用 Video-R1 的 0.3 量级 | **设想，无论文做过此改造**；实现需改 rollout 逻辑，难度高 |
| L3 证据奖励 | 要求模型在 `<think>` 中引用时间段，用 §6 的 gated tIoU | 设想，依赖 §6 |
| L4 评测 | 每个检查点同时报 full / blind / transcript-only 准确率及 **video-gain = full − blind**；训练后若 blind 上升而 video-gain 不升，则判为学到文本先验 | 评测方案，见 §9 |

建议 MVP 只做 L0+L1+L4，**不做 L2/L3**（先确认流水线与基线）。

## 6. 奖励函数设计

### 6.1 MVP 奖励（已有文献验证的最小形式）
`R = R_acc + 0.1·R_fmt`
- `R_acc = 1` 若抽取的首个 `<answer>X</answer>` 与 gold 一致，否则 0（严格抽取，格式不对记 0，防刷）。
- `R_fmt = 1` 若输出严格符合 `<think>...</think><answer>[A-D]</answer>` 且 think 长度在 [20, 300] token 内，否则 0；这是 R1-Omni / DeepSeek-R1 的 acc+format 形式 [V]，长度区间借 Video-R1 的有界长度奖励思想（其 [320,512] 区间对应长 CoT，我们答案短，数值需自行定）[I]。
- 不使用 LLM 评审奖励：HumanOmniV2 消融里去掉 context/logical 奖励只掉约 0.9 分 [R，Pith 评论质疑该消融证据弱，未能取回页面]；成本高、易漂移（AffectOmni 报告校准漂移 [R，低置信]）。
- 不使用 KL（沿 verl 官方 GSPO 示例 `use_kl_loss=False`）；如发现漂移，再开 `kl_loss_coef=0.001, kl_loss_type=low_var_kl` [V 默认值]。

### 6.2 后续扩展（设想，待验证，按成本升序）
1. **证据定位奖励**（意图/信念题）：模型在 think 中写 `<t>start-end</t>`；`R_loc = 1[答对]·tIoU^γ`（仅在答对时发放，参照 VideoRFT 的正确性门控与 Open-o3 Video 的时间门控；Open-o3 的高斯邻近 σ 从 4 退火到 1 [R]）。标注来自 audit 的 `anchor_time_s`。注意：只在有时间标注的题上计算，其余项为 0；权重≤0.3 以防盖过准确率。
2. **时间依赖奖励**：对 T2（跨轮次）题，用"打乱对话片段顺序"的输入估计 `p̂_shuf`，`R_temp = α·1[p̂_ordered > p̂_shuf]`（Video-R1 T-GRPO 形式，α=0.3，仅对答对的有序样本加分）[V 论文形式；对话场景有效性未验证 I]。
3. **意图 / 信念推理质量**：优先用**可验证代理**而非评审：要求输出 `<belief>` 字段列出"谁相信什么"，与卡片里的 `in_scene_facts` / 标注做集合匹配（F1）。需要为题目增加结构化金标；目前导出里只有 evidence/cot，**没有**该金标 [I]。若用 LLM 评审，采用 AffectOmni 式组内对比而非绝对打分，且必须给出参考答案（Qwen3-Omni 报告亦如此）[R]。
4. **"先描述后答题"格式**（HumanOmniV2 的 `<context>`、Visionary-R1 的 caption）：Visionary-R1 的 caption 奖励存在"caption 看过选项而泄漏"的隐患 [I]，若采用，caption 应在题目出现前生成，这需要两阶段 rollout，难度高。

## 7. Rollout 与训练配置（基于 verl 官方 GSPO 示例，参数值多为起点而非调优结果）

来源与取值依据：
- verl `examples/gspo_trainer/run_qwen3_30b_a3b_megatron.sh`：`loss_mode=gspo`、`loss_agg_mode=seq-mean-token-mean`、`clip_ratio_low=3e-4`、`clip_ratio_high=4e-4`、`clip_ratio_c=10.0`、`adv_estimator=grpo`、`use_kl_loss=False`、`entropy_coeff=0`、`rollout.n=16`、lr 1e-6 [V]。
- verl-omni AVQA LoRA 脚本：LoRA r=32，`target_modules=[q_proj,k_proj,v_proj,o_proj]`，`exclude_modules` 排除 talker/code2wav/visual/audio_tower，`lora.merge=True`，rollout TP=2，`gpu_memory_utilization=0.7` [V]。
- 健康指标（README）：`training/rollout_actor_probs_pearson_corr` > 0.995，`rollout_corr/log_ppl_diff` ≈ 0.001 [V]。

| 参数 | MVP 取值 | 依据 / 备注 |
|---|---|---|
| 算法 | `adv_estimator=grpo`, `policy_loss.loss_mode=gspo`, `loss_agg_mode=seq-mean-token-mean` | [V] |
| 组大小 `rollout.n` | 8（显存不足退 4） | 常见 8（Video-R1、HumanOmniV2）；p≈0.25 时 n=4 全错概率约 32%，n=16 约 1%（二项估计）[I]；成本与信号折中 |
| 裁剪 | low 3e-4 / high 4e-4 | 官方 GSPO 示例 [V] |
| 学习率 | 1e-6（LoRA 可试 5e-6） | 官方示例 1e-6；LoRA 取值 [I，需扫描] |
| 微调方式 | LoRA r=32，注意力投影 | 唯一有 4 卡文档的路径 [V] |
| 每步 prompts | 16–32（共 128–256 rollout） | 小数据集 [I] |
| 训练 epoch | ≤3，按视频划分的验证集早停 | 小数据记忆风险 [I] |
| 响应长度 | `max_response_length=512` | 答案短；overlong 惩罚不需要 [I] |
| 提示长度 | `max_prompt_length=8192` | 视频 token 主导；采样 `fps=1, max_frames≤24, max_pixels=100352`（照 nextqa 脚本）[V 取值]|
| 音频 | 独立音轨 16kHz，`use_audio_in_video=false` | 受支持路径 [V] |
| 温度 | rollout 1.0 | DAPO/Video-R1 常用；Qwen 推理示例用 0.6 [I] |
| 其他 | `mm_processor_cache_gb=0`（遇音频崩溃时）、`attn_implementation=sdpa`、`use_remove_padding=false` | 取自 NPU nextqa 脚本与 PR #305 [V] |
| KL | 关 | 官方示例 |
| 选项顺序 | 每个 epoch 重洗选项（同时重映射 gold） | 去位置偏置；无论文消融 [I] |

## 8. 最小可运行实验（MVP）

目标：**证明流水线可跑、奖励在上升、并能检出 question-only 捷径**，不追求绝对精度。

### 8.1 步骤
- **S0 环境（无训练）**：确认 4×H100 驱动≥580（或 535+cuda-compat）、CUDA 13、磁盘、主机内存；按 verl-omni `docs/start/install.md` 用 `uv` 建环境或用 `Dockerfile.cuda`。官方脚本在 gsm8k 或 AVQA 上冒烟 ≥10 步，核对健康指标。
- **S1 数据**：由 `export` 生成的 `rlvr_train.jsonl` 转成 parquet（仿 `nextqa.py`），含视频绝对路径与音轨解码；人工把抽检过的题 `training_eligible` 置真；按视频划分 train/val/test。
- **S2 基线（仅推理）**：用 vLLM-Omni 在 val/test 上对 5 种输入（§5 L1）各采样 k=8，得 `p_full, p_blind` 与初始 video-gain；同时在 IntentBench/MuMA-ToM 子集上测基线。
- **S3 过滤**：保留 `p_full>p_blind` 且 `0<p_full<1` 的训练题；记录被丢题数。
- **S4 训练**：GSPO + LoRA，奖励 §6.1，≤3 epoch，每 N 步在 val 上跑 §9 指标。
- **S5 消融（仅 S4 稳定后）**：见 §9.3。

### 8.2 启动命令框架（占位，**未运行，未验证**；变量名以实际 verl-omni 脚本为准）
```bash
# 在 verl-omni 仓库根目录，复制 examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh 后修改
export VERL_USE_EXTERNAL_MODULES=verl_omni
python3 -m verl_omni.trainer.main_omni \
  algorithm.adv_estimator=grpo \
  actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.actor.clip_ratio_low=0.0003 \
  actor_rollout_ref.actor.clip_ratio_high=0.0004 \
  actor_rollout_ref.actor.clip_ratio_c=10.0 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.model.path=Qwen/Qwen3-Omni-30B-A3B-Instruct \
  actor_rollout_ref.model.lora_rank=32 \
  data.train_files=$DATA/train.parquet data.val_files=$DATA/val.parquet \
  data.max_prompt_length=8192 data.max_response_length=512 \
  data.custom_cls.path=<自定义 dataset，仿 pkg://verl_omni.utils.dataset.nextqa_rl_dataset> \
  data.custom_cls.name=<自定义类名> \
  ++data.mm_processor_kwargs.use_audio_in_video=false \
  reward.reward_manager.source=register reward.reward_manager.name=naive \
  reward.custom_reward_function.path=$PWD/rsi_reward.py \
  reward.custom_reward_function.name=compute_score \
  trainer.n_gpus_per_node=4 trainer.nnodes=1 \
  trainer.total_epochs=3 trainer.save_freq=20 trainer.test_freq=10 \
  trainer.project_name=rsi_rl trainer.experiment_name=mvp_gspo_lora
```
自定义奖励文件（示意）：
```python
import re
def compute_score(solution_str, ground_truth, **kwargs):
    gt = re.search(r"<answer>\s*([A-D])\s*</answer>", ground_truth).group(1)
    ok_fmt = re.fullmatch(r"\s*<think>.{20,}</think>\s*<answer>\s*[A-D]\s*</answer>\s*", solution_str, re.S) is not None
    m = re.search(r"<answer>\s*([A-D])\s*</answer>", solution_str)
    acc = 1.0 if (m and m.group(1) == gt) else 0.0
    return {"score": acc + 0.1 * float(ok_fmt), "accuracy": acc, "format": float(ok_fmt)}
```
上述 hydra 键名中，`policy_loss.loss_mode`、`loss_agg_mode`、`clip_ratio_*`、`use_kl_loss`、`entropy_coeff`、`rollout.n`、`reward.custom_reward_function.*`、`data.custom_cls.*`、`mm_processor_kwargs.use_audio_in_video` 来自调研读到的脚本/yaml；`lora_rank` 等路径前缀、模型路径写法需对照实际 AVQA 脚本核对 [未逐键验证]。

## 9. 评测与消融

### 9.1 指标
- 主指标：保留测试集准确率（按视频切分），以及外部集 IntentBench（先做泄漏检查）、MuMA-ToM 子集。
- **捷径指标**：`acc_full`、`acc_blind`（无视频无文字稿）、`acc_transcript`（仅转写）、**`video_gain = acc_full − acc_blind`**，另报 `acc_blackscreen`、`acc_shuffled_options`。
- 训练过程：reward 均值、accuracy、format 率、响应长度、`rollout_actor_probs_pearson_corr`、`log_ppl_diff`、被过滤组比例、各组 0/1 率。
- 统计：每个设置 ≥3 个种子或至少对测试题做 bootstrap CI；测试集仅 ~15 个视频时区间会很宽，必须如实报告，**不得在小测试集上宣称显著性** [I]。

### 9.2 判据
- 通过：`acc_full` 上升且 `video_gain` 不降；格式率 >95%；健康指标达标。
- 失败信号：`acc_blind` 随训练同步上升而 `video_gain` 不变 → 学到文本先验；响应长度坍塌或 think 内容与答案不一致（Think-or-not-think 报告的现象）。

### 9.3 消融（按优先级）
1. Instruct 基线（无 RL）。
2. **GSPO（主）** vs GRPO（`loss_mode=vanilla`）：检验 MoE 稳定性主张在多模态上是否成立（文献空白）。
3. 数据过滤 on/off（L1）。
4. 直接答案（无 think）vs think+answer（No-Thinking-RFT 与 2608.13239 提示直接答案可能持平）。
5. 加 L2 blind 对比奖励 / 加 §6.2 证据奖励。
6. SFT→RL（见 §10）。
7. 控制臂：**question-only 训练臂**（训练时不给视频）。若其测试增益接近完整臂，则说明数据/奖励仍有捷径——这是最有信息量的单个对照 [I]。

## 10. 直接从 Instruct 做 RL vs 先 SFT 再 RL

| | 直接 RL（推荐起点） | SFT → RL |
|---|---|---|
| 证据 | Qwen3-Omni 的 Thinker 已含 SFT+蒸馏+GSPO 后训练 [V 报告]；EchoInk-R1、Omni-R1(音频)、ToM-RL 直接 RL | HumanOmniV2、Video-R1 先冷启动；Video-R1 消融去掉 SFT 冷启动 avg 57.4→53.8 [R]（该结论针对 Qwen2.5-VL 基座与 165K CoT，不一定迁移到已强对齐的 Instruct） |
| 数据需求 | 只要 (题, 答案) | 需要高质量推理链；本仓库的 `cot` 来自 Gemini 教师，规模 ~100，**远不够 SFT** |
| 风险 | 样本少时奖励信号稀；格式遵循需靠格式奖励 | SFT 会过拟合/学到文本先验：HumanOmniV2 中 SFT(CoT) 反而 62.03，低于基座 64.20 [R]；2608.13239 的仅问题 SFT +15.1% [R，低置信] |
| 工程 | 一步到位，同一套 verl-omni | 多一个 ms-swift/LLaMA-Factory 流程（ms-swift Omni SFT 有脚本 [V]），但需对齐 chat 模板与 LoRA 合并 |
| 建议 | **MVP 用此路径** | 仅当直接 RL 的格式/推理链不稳定，且已有 ≥数千条经审计推理链时再做；先用 SFT 做"捷径探测"对照 |

## 11. 实现难度与来源汇总

| 方案 | 状态 | 难度 | 主要来源 |
|---|---|---|---|
| verl-omni + GSPO + LoRA，acc+format 奖励 | 官方文本/图音脚本已记录；**视频+音频 FSDP-LoRA 无已记录 GPU 运行** | 中（环境重：CUDA13/torch2.14/transformers5） | verl-omni README、脚本、pyproject |
| 自定义视频 Dataset + 音轨分离 | 有 NExT-QA 模板可抄 | 中 | `nextqa.py`、`NextQARLHFDataset` |
| 离线学生 pass@k 过滤（L1） | 设想，方法有文献先例（Long-RL、HumanOmniV2） | 低–中（只需推理） | Long-RL 2507.07966；HumanOmniV2 |
| Blind 对比奖励（L2） | **设想，无先例** | 高（改 rollout） | 改自 Video-R1 |
| 时间定位 tIoU 奖励 | 设想；文献有先例（非 MCQ） | 中 | Open-o3 Video 2510.20579；Time-R1 2503.13377 |
| LLM 评审奖励 | 文献验证但收益小、成本高 | 中–高 | HumanOmniV2 2506.21277 |
| 全参数 RL 于 4×H100 | **无文档，不推荐** | 很高 | — |
| 交错 audio-in-video 训练 | **官方未支持** | 很高 | PR #547/#305 |

## 12. 待办与风险清单

1. 上机前：恢复 SSH，核对驱动 580+/CUDA 13/显存/磁盘；先在官方 AVQA 脚本上冒烟。
2. 数据：人工抽检后才可置 `training_eligible=True`；记录被抽检数量。
3. 视频+音频训练路径需自己验证（我们是第一次在此栈上跑视频），预留 debugging 时间。
4. 小数据：~100 题只是开发集；规模化需继续生产（用现有管线，需用户批准）。
5. 本报告所有超参均为起点，**没有任何一项在本任务上验证过**。
6. 调研来源中的 2608.* 论文与 Pith 评论为低置信。

## 附录 A. Batch 2 最终状态、费用、错误与导出清单（任务 A）

### A.1 处理经过
- 接手时生产进程已退出（用户手动运行于 18:51 结束），103 题中 34 题为 `incomplete_call`，原因全部是网关 HTTP 429 "temporarily busy"（10:12–10:37 UTC，共 280 次）。
- 未改动任何生产代码/配置。新增独立包装脚本 `tools/tqa_v2_resume_b02.py`：仅在进程内把 teacher 重试改为 6 次、退避 30 s×2^(n-1)（30/60/120/240/480 s）+0–25% 抖动，并发由 4 降为 1；其余（提示词、模型、核验项、`decide()` 规则、修复次数上限）全部沿用生产路径，**质检标准未降低**。调用 `cmd_batch(k=2)`，该函数跳过已完成的标注/卡片/生成，已通过/已淘汰题不重复核验。**未启动 Batch 3，未生成新题。**
- 重跑期间 429 为 0 次；仅新增 2 次读超时（由重试消化）。重跑日志：`outputs/tqa_v2/resume_b02.log`，退出码 0。

### A.2 Batch 2 最终状态（103 题全部定论，incomplete_call = 0）
| 状态 | 题数 |
|---|---|
| valid_strict | 25 |
| valid_standard | 22 |
| rejected | 56 |
| incomplete_call | 0 |

- 新题有效 47（batch_02）；全部首次尝试均未直接通过（first_attempt_valid=0），47 题均经 1 次修复后通过（102 题进入修复，修复成功率 47/102）。
- batch_02 最终拒绝原因（计次，一题可含多项）：`shortcut:question_options_only` 44、`tom:capability_mismatch` 17、`tom:explicit_statement` 7、`tom:other` 3、`correctness:other_option_defensible` 3、`format:option_length_ratio` 2、`evidence:claim_unsupported` 2、`format:paraphrase_options` 1、`T2_cross_turn:single_utterance` 1。
- batch_02 有效题能力分布：social_goal 25、intention 13、belief 5、emotion 2、knowledge 2；目标类别 T1 30 / T2 17。

### A.3 累计有效题
| 来源 | 题数 | strict / standard |
|---|---|---|
| history | 29 | 19 / 10 |
| batch_01 | 41 | 30 / 11 |
| batch_02 | 47 | 25 / 22 |
| **合计** | **117** | **74 / 43** |

（原目标 ≥100 总数、≥60 新题：已达成，新题 88。）能力分布：social_goal 47、intention 43、belief 13、emotion 10、knowledge 4；**belief 仅 13 题**，与本方案关注的"信念推理"目标相比偏少，应在后续生产或奖励设计中考虑。

### A.4 费用
- 本地按单价估算（list，输入 $0.75/M、输出含思考 $3.75/M）：V2 累计 $26.58（history 2.34 + batch_01 11.97 + batch_02 12.31 + batch_03 0）。本次重跑新增约 $1.84（batch_02 从 $10.47 到 $12.31）。
- 网关快照（flash 模型，各 run 目录的 `cost/gateway_snapshots.jsonl`，区间可能互相重叠，仅作参考）：list 合计 history 9.23 / batch_01 15.99 / batch_02 19.29，actual 合计 2.31 / 4.00 / 4.82 ≈ $11.13。**两种口径差异大，以网关实际账单为准**，本地估算含重试与 DNS 失败的保守计入（见 `discount_unbilled_dns`）。
- 配额：batch_02 快照 quota 剩余从 255.91 降到 236.99（最后一次快照；未做重跑后新快照）。

### A.5 错误记录（`outputs/tqa_v2/batch_02/errors.jsonl` 全量）
- connection 1174（其中 getaddrinfo/DNS 905，发生于 08:23–08:44 UTC 断网；"Server disconnected" 259；SSL EOF 10）；
- api 429：280（10:12–10:37 UTC，已重跑解决）；
- timeout 7；schema 5（含 `$schema` 额外属性 3、枚举/证据引用各 1）。
- 重跑阶段新增：timeout 2，429 为 0，connection 0。

### A.6 数据导出清单（`outputs/tqa_v2/export/`）
本次执行了离线命令 `tqa_v2.py stats` 与 `export`（不调 API；写入 V2 自己的目录；此前 `export/` 不存在，`stats.json` 已重写）。
- `rlvr_train.jsonl`：117 条（旧文件不存在，无覆盖）；
- `export_summary.json`：去重前 117，去重后 117，重复 0；答案字母 A30/B28/C29/D30；
- `audit/`：117 个逐题审计 JSON（含选项重排映射、证据、cot、核验结果）；
- `outputs/tqa_v2/stats.json`：分 run 统计；
- 泄漏检查：视频指纹 partial 113 / full 4；IntentBench n-gram 命中 **44 题**（需复核）；
- 全部记录 `training_eligible=False`、`human_spot_check=not_done`、`auto_qc_passed=True`，**训练前必须人工抽检并显式放行**。
- 未清理项：batch_03 仅有选择文件（100 选中、0 标注），未使用；batch_02 的 `attempts.jsonl` 为追加式，保留全部历史尝试（含 incomplete_call 记录），最终状态取每题最后一次尝试。
