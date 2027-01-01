# SFT Data & Training Plan (RL-Preparatory SFT for Qwen2.5-Omni, Task E)

> **Plan Date:** 2026-12-08  
> **Primary Objective:** Design an **RL-preparatory SFT stage** between Round 1 Mixed GRPO and Round 2 RL on **Qwen2.5-Omni** that improves format reliability, short evidence grounding, boundary-case coverage, and post-RL exploration headroom — **NOT** maximizing standalone SFT accuracy or overfitting long CoT templates.

---

## 1. Code Audit of Existing Qwen2.5-Omni Training & Evaluation Stack (`d:\omni_rsi\`)

Every architectural decision below is grounded in exact code paths audited in `d:\omni_rsi\`:

| Component | Exact Code Reference | Current Implementation Status | Critical Audit Findings & Alignment Requirements |
|---|---|---|---|
| **Model & Processor** | `d:\omni_rsi\rl_train.py:273-294` (`load_model`, `install_qwen25_vision_patch`) | **已实现** | Loads `Qwen2_5OmniForConditionalGeneration` (`enable_audio_output=False`, `bfloat16`, `sdpa`), patches `Qwen2_5OmniVisionSdpaAttention`, returns `(model.thinker, Qwen2_5OmniProcessor)`. |
| **Chat Template** | `d:\omni_rsi\video_input.py:110-114` (`build_inputs`) | **已实现** | Automatically prepends Qwen2.5-Omni's official system prompt (`"You are Qwen, a virtual human..."`) before `messages`, then calls `processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)`. **Must be identical in SFT, RL, and Eval!** |
| **Video & Audio Inputs** | `d:\omni_rsi\video_input.py:21-144` (`video_shape`, `decode_frames`, `decode_audio`, `build_inputs`); `configs/qwen25.json:28-32` | **已实现** | `nframes=64, max_pixels=200704, fps=4`, `use_audio_in_video=True` (audio resampled to mono via `PyAV`, passed via `processor(text=..., audio=audio, videos=[video], videos_kwargs={..., use_audio_in_video: True})`). Dynamically shrinks visual budget if prompt+audio approaches `max_position_embeddings`. |
| **Assistant-Only Loss Mask** | `d:\omni_rsi\rl_train.py:351-368` (`response_logits`), `450-472` (`supervise_option`) | **已实现 (inside GRPO)** | Concatenates `prompt_ids + target_ids`, registers an `lm_head` forward pre-hook slicing hidden states `[length-1 : -1]`, and computes `F.cross_entropy(logits, target.flatten())` **strictly on assistant completion + EOS tokens** (zero prompt loss!). |
| **LoRA Target Modules** | `d:\omni_rsi\rl_train.py:296-310` (`attach_adapter`); `configs/qwen25.json:48-49` | **已实现** | Freezes entire `thinker` (including `visual` and `audio_tower`); attaches LoRA (`r=16, alpha=32, dropout=0.0`) ONLY to `thinker.model` attention projections `["q_proj", "k_proj", "v_proj", "o_proj"]`. |
| **Label Padding & EOS** | `d:\omni_rsi\rl_train.py:329, 459-460` | **部分实现 (EOS risk)** | Single-sample unpadded teacher-forcing (`batch_size=1` per backward, accumulated across window), so no pad-token loss leakage. **Risk flagged in `audit/03_training_audit.md §6.3`:** `generate_one()` uses `thinker.generation_config.eos_token_id` (can be a list, e.g. `[151645, 151643]`), whereas `supervise_option()` appends only `processor.tokenizer.eos_token_id`. Standalone SFT must verify EOS matches `<|im_end|>` (`151645`). |
| **Checkpoint Load/Save** | `d:\omni_rsi\rl_train.py:299-324, 388-396` (`attach_adapter`, `reference_policy`, `save_checkpoint`) | **已实现** | Saves PEFT adapter (`adapter_config.json`, `adapter_model.safetensors`, `save_embedding_layers=False`), `optimizer.pt`, and `trainer_state.json` atomically. Crucially, `--parent-adapter` loads the previous round's LoRA as BOTH trainable `default` AND frozen `round_parent` for KL! **Therefore, SFT MUST produce a PEFT adapter with the exact same LoRA rank (`r=16`), alpha (`32`), and `target_modules` so Round 2 RL can load the SFT checkpoint seamlessly via `--parent-adapter`!** |
| **Standalone SFT Trainer** | `d:\omni_rsi\rl_train.py:450-472` (`supervise_option` inside Mixed GRPO only) | **未实现 (standalone)** | Currently SFT CE only runs as an auxiliary term (`hard_answer_weight=0.25`) on all-wrong or `demonstration`-bearing items inside `rl_train.py`. **Requires a lightweight standalone `sft_train.py` (~180 lines) directly reusing `load_model`, `attach_adapter`, `build_inputs`, `response_logits`, `training_view`, and `save_checkpoint` from `rl_train.py`!** |
| **Evaluation Parser** | `d:\omni_rsi\rl_train.py:183-192` (`parse_choice`); `d:\omni_rsi\pipeline.py:59-72` (`evaluate`) | **部分实现 (PROTOCOL GAP!)** | **CRITICAL FINDING:** `rl_train.py` trains `mixed-grpo` on BOTH `direct` and `evidence` modes (`response_mode()` alternates 50/50 by epoch), and `parse_choice(text, mode)` strictly parses BOTH: `direct` expects bare single letter `A-E`; `evidence` requires `≥2` lines, exactly ONE `ANSWER:` line, and final line matching `^\s*ANSWER:\s*([A-E])\s*$`. **HOWEVER, `pipeline.py:62-63` (`evaluate()`) hardcodes `prompt_text(row)` (default `mode="direct"`) and `tokens=8`!** It never evaluates `evidence` mode! |
| **Prompt Protocols (`direct`, `evidence`, `answer_text`)** | `d:\omni_rsi\rl_train.py:161-174` (`prompt_text`) | **已实现** | Three explicit task-conditioned modes already exist in `rl_train.py`: (1) `direct`: `"Output only its letter."`; (2) `evidence`: `"In one or two sentences, connect a specific action or spoken line in the clip to your interpretation. On a separate final line write Answer: X..."`; (3) `answer_text`: `"Return only the full text of the correct option, without its letter."` |

---

## 2. Protocol Alignment Matrix (SFT Target ↔ RL Reward ↔ Benchmark Eval)

To guarantee zero train/test format mismatch (and avoid destroying `direct` mode while teaching `evidence` mode), V3 locks a **strict task-conditioned dual-mode protocol** reusing `rl_train.py:161-196` verbatim:

| Mode Key | Prompt Instruction (`rl_train.py:164-170`) | SFT Target Format (`+ <|im_end|>`) | RL Reward Parser (`rl_train.py:183-196`) | Benchmark Evaluation Protocol |
|---|---|---|---|---|
| **`direct`** | `"Return exactly one of A, B, C, D. Output only its letter."` | `"{answer}"` (1 token + EOS) | `candidate in ("A","B","C","D")` → `+1 / 0 / -0.1` | `tokens=8`, `parse_choice(raw, "direct")` (matches existing `pipeline.py:62` AND IntentBench Social-IQ direct eval!) |
| **`evidence`** | `"In one or two sentences, connect a specific action or spoken line in the clip to your interpretation. On a separate final line write Answer: X, replacing X with the single best option letter."` | `"{concise_1_to_2_sentence_grounded_evidence}\nAnswer: {answer}"` (30–80 tokens + EOS) | `len(lines) >= 2`, exactly 1 `ANSWER:` line, last line `^ANSWER:\s*([A-E])$` → `+1 / 0 / -0.1` | `tokens=128`, `parse_choice(raw, "evidence")` — **add `eval_mode` parameter to eval runner so both `direct` and `evidence` are scored on Val & IntentBench!** |
| **`answer_text`** *(Optional only)* | `"Return only the full text of the correct option, without its letter."` | `"{option_text}"` | *(Not used as RL rollout mode; only fallback CE in `rl_train.py:455`)* | Do **NOT** mix into standalone SFT unless ablating letter-invariance; keep SFT strictly conditioned on `direct` and `evidence`. |

**Anti-Leakage Option Shuffling Rule for SFT:**
- Every SFT `evidence` demonstration MUST contain **zero option letters** (e.g., never say `"Option B is wrong"`), matching `d:\omni_rsi\pipeline.py:144`!
- This allows `training_view(row, seed, epoch)` (`rl_train.py:144-158`) to freely shuffle option letters A/B/C/D during SFT epochs while dynamically updating only the trailing `\nAnswer: {shuffled_letter}` — preventing letter-memorization!

---

## 3. RL-Preparatory SFT Data Recipe (150–250 Independent Questions)

Grounded in **PEAR (`2602.01058`)**, **Route Diversity (`2609.33780`)**, and **VETO (`2611.25776`)**, we strictly avoid long Teacher CoT templates and optimize for **format discipline + short evidence grounding + boundary coverage + route diversity**:

### 3.1 Four SFT Data Slices (Target Total: ~200 Questions, 150–250 Range)

| Slice | Target Share (N ≈ 200) | Source (from Student Pilot D6) | Training Mode Mix | Target Content & Length Constraint | Purpose for Round 2 RL |
|---|---:|---|---|---|---|
| **S1. Format Calibration** | 25% (~50 QAs) | Items where Student got right answer in `direct` OR failed format (`fmt_evidence < 0.75`) | 50% `direct` + 50% `evidence` | Clean 1-sentence cue→answer + `\nAnswer: X` (20–45 words) and clean 1-letter `direct` targets | Eliminates `-0.1` format penalties during Round 2 RL rollouts while preserving `direct`-mode instruction following |
| **S2. Short Evidence Reasoning** | 40% (~80 QAs) | `valid_strict` items with `0 < p_full ≤ 0.50` and `video_gain ≥ 0.25` | 80% `evidence` + 20% `direct` | 1–2 sentences (30–65 words) linking **1 concrete audio/visual cue** + **1 cross-turn/mental-state link** → `\nAnswer: X`; audited against Evidence Card facts | Teaches grounded multimodal evidence extraction without verbose Teacher style overfitting |
| **S3. Boundary-Case SFT** | 25% (~50 QAs) | Human-verified `p_full == 0` items + high-error `Entity Swap`, `Temporal Swap`, `Mental State Swap`, and `nonliteral_communication` / `emotion` / `belief` cases | 75% `evidence` + 25% `direct` | Concise contrastive justification (1–2 sentences explicitly naming the decisive speaker/moment/nonverbal cue that separates the target state from the trap) | Moves `p̂ = 0` items into `0 < p̂ < 1` so Round 2 GRPO gains non-zero advantages (`2609.33780`) |
| **S4. Capability Retention / Anchor** | 10% (~20 QAs) | High-confidence Round-1 `direct` solved items (`p_full ≥ 0.75`, `video_gain ≥ 0.25`) | 100% `direct` | Bare gold letter `{answer}` | Prevents catastrophic forgetting of Round 1 `direct` accuracy and curbs `evidence`-mode bleed into `direct` prompts |

### 3.2 CPU Route-Diversity Selection Filter (Zero API Cost, Adapted from arXiv:2609.33780)
Before finalizing the 150–250 SFT set from verified candidates, compute a deterministic **Route Fingerprint** per item:
`fp = (primary_skill, question_mechanism, modality_tag, rationale_pattern, opening_bigram_bucket, length_bin)`
where `rationale_pattern ∈ {visual_action_to_state, prosody_or_tone_override, cross_turn_cause_link, speaker_contrast, belief_vs_reality}` is tagged by lightweight regex/metadata rules from `evidence[]` + `demonstration`.
- Greedily select items maximizing uncovered fingerprint tuples;
- Enforce hard caps: no single `primary_skill` > 30% of SFT, no single opening trigram > 8% of SFT, no single dialogue > 2 SFT items, **zero dialogue overlap** with Round 2 RLVR train or `train_val` (except optional controlled S4 retention slice).
- **Strict Length Guard:** Reject/trim any `evidence` demonstration `> 80 words` (~105 tokens, well inside `reasoning_tokens=128`) or containing boilerplate markers (`"Step 1"`, `"Option A"`, `"In conclusion"`, `"Let's analyze"`).

### 3.3 SFT JSONL Data Format (100% Compatible with `rl_train.py:read_rows`)

```json
{
  "id": "tqa3-b01-0416-q1",
  "source_id": "d416",
  "split": "sft_train",
  "sft_slice": "evidence_demo",
  "sft_mode": "evidence",
  "media": {"video": "videos/d416.mp4", "duration_s": 15.7},
  "prompt": {
    "question": "When the woman standing near the forklift speaks for the first time, why does she make this remark?",
    "options": {"A": "...", "B": "...", "C": "...", "D": "..."}
  },
  "answer": "A",
  "demonstration": "She cuts off her coworker's proposal to trade security-guard duty, showing she wants to reject swapping roles rather than explain a tool or address the man in the box.",
  "labels": {"primary_skill": "intention", "skills": ["intention"], "mechanism": "answer_alignment", "modality": "dialogue_contextual"},
  "training_eligible": true
}
```
Notice this matches `rl_train.py:134` (`demonstration`) and `rl_train.py:456-458` (`demonstration + "\nAnswer: " + answer`) with zero schema friction!

---

## 4. Comparable Experimental Design (Arms A, B, C + Optional C2)

All arms start from the **exact same Round 1 Mixed GRPO Qwen2.5-Omni LoRA checkpoint (`R1_ckpt`)**, use the **exact same Round 2 RLVR dataset (`500–800` items)**, **identical Round 2 RL hyperparameters**, and **identical held-out evaluation suites**:

| Arm | Pipeline Trajectory | SFT Dataset & Mode | Purpose / Hypothesis Tested |
|---|---|---|---|
| **Arm A (Control)** | `R1_ckpt → Round 2 RL` | None (0 SFT steps) | Establishes pure-RL baseline on expanded V3 RLVR data (tests whether SFT is needed at all) |
| **Arm B (Format SFT)** | `R1_ckpt → Format SFT → Round 2 RL` | **Format-only SFT** (~100–120 items: S1 + S4, emphasizing strict `direct` & concise 1-sentence `evidence` syntax on already-solvable or near-solvable items) | Isolates whether fixing format compliance alone unlocks higher Round 2 RL reward efficiency without shifting semantic policy |
| **Arm C (Mixed RL-Prep SFT)** | `R1_ckpt → Mixed SFT → Round 2 RL` | **Full RL-Prep SFT** (~200 items: S1 Format 25% + S2 Short Evidence 40% + S3 Boundary Cases 25% + S4 Retention 10%, selected by CPU Route Diversity) | Tests core hypothesis: diverse, short, evidence-grounded SFT + boundary cases yields higher **post-RL** accuracy, `pass@8`, and `video_gain` than Arms A and B |
| **Arm C2 *(Optional Ablation if C shows pre-RL entropy drop)*** | `R1_ckpt → KL-Anchored Mixed SFT → Round 2 RL` | Same 200 items as Arm C, adding light forward KL penalty (`kl_beta_sft = 0.02`) to frozen `R1_ckpt` (PEAR-inspired support preservation without needing Gemini $\pi_\beta$ logprobs) | Tests whether anchoring SFT to `R1_ckpt` preserves exploration headroom and improves post-RL transfer (`2602.01058`) |

### 4.1 Recommended Hyperparameters & LoRA Configuration

| Parameter | SFT Stage (`Arms B / C`) | Round 2 RL Stage (`All Arms`) | Rationale |
|---|---|---|---|
| **Base + Starting Adapter** | `Qwen2.5-Omni` + load `R1_ckpt` LoRA trainable (`r=16, alpha=32`) | Load post-SFT (or `R1_ckpt`) adapter as both trainable `default` and frozen `round_parent` | Exact adapter continuity (`rl_train.py:299-305`); zero rank/module mismatch |
| **LoRA Modules & Freeze** | `q_proj, k_proj, v_proj, o_proj` on `thinker.model`; `visual` & `audio_tower` frozen | Same (`rl_train.py:298-308`) | Identical parameter subspace; avoids vision/audio destabilization on 200 SFT samples |
| **Learning Rate & Schedule** | **`3e-6`** (sweep `[2e-6, 5e-6]` only if needed), cosine decay with 10% warmup | `1e-5` (keep fixed to Round 1 `configs/qwen25.json:46` for controlled comparison) | Low SFT LR prevents crushing Round-1 policy entropy (`2602.01058`) |
| **Epochs & Batch** | **1–2 epochs** (evaluate after Epoch 1 AND Epoch 2; pick checkpoint by **pre-RL `pass@8` + `fmt_valid` + `mixed_rate`**, NOT lowest SFT loss!), `grad_accum = 8` (~25–50 optimizer steps total) | `num_epochs = 1–2` (early stop on `train_val` `video_gain`), `num_generations = 8`, `policy_iterations = 2`, `kl_beta = 0.04` | 25–50 gentle SFT steps prevent memorization on 150–250 multimodal items |
| **Option Shuffling** | Enabled (`training_view`, `rl_train.py:144-158`) | Enabled | Prevents position/letter shortcut learning |
| **Media Budget** | `nframes=64, max_pixels=200704, fps=4, use_audio_in_video=True` | Identical | Exact train/eval media parity |

### 4.2 Mandatory Evaluation Metrics (Pre-RL Checkpoint Gate AND Post-RL Final Eval)

Report every metric on (1) **Independent Train-Side Val** (`80–120` QAs, never trained on) and (2) **IntentBench Held-Out** (`2,689` QAs, stratified by ATOMS skill profile + Social-IQ / EMER / MDPE):
1. **Primary Accuracy (`acc_full_direct` & `acc_full_evidence`):** Both modes scored cleanly with strict `parse_choice`.
2. **Shortcut Control (`acc_blind` & `video_gain = acc_full - acc_blind`):** Mandatory `VETO` guard — a run is **INVALID/FAILED** if `acc_full` rises only because `acc_blind` rose while `video_gain` stayed flat or dropped!
3. **Format Validity (`fmt_direct`, `fmt_evidence`):** Target `≥ 98%` direct, `≥ 95%` evidence.
4. **Option Permutation Consistency:** Accuracy on cyclic-permuted option sets & consistency rate (`both_correct / any_correct`).
5. **Pre-RL Readiness Diagnostics (After SFT, Before Round 2 RL):** `pass@1`, `pass@8`, and **mixed-outcome prompt fraction (`0 < p̂ < 1`)** on a 64-item RLVR probe subset (`2602.01058`, `2609.33780`). If SFT collapses `pass@8` or `mixed_rate` relative to `R1_ckpt`, roll back to Epoch 1 or lower LR before spending GPU hours on Round 2 RL!
6. **Per-Skill ATOMS Breakdown:** Separate accuracy tracking on `emotion`, `nonliteral_communication`, `belief`, `intention`, `desire`, `knowledge`, `percept` (plus EMER sample-F1 kept strictly separate from accuracy).
