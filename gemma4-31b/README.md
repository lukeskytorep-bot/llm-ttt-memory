# Gemma 4 31B — RV TTT Hybrid Memory Gateway (`gemma4-31b/`)

*Status as of December 23, 2026*

Production **Test-Time Training (TTT)** OpenAI-compatible gateway for **Gemma 4 31B (`RV Core40` — `itHead` & `head10`, 4-bit `BNB NF4`)**.  
Instead of pasting chat logs or RAG snippets into the prompt, this server consolidates lasting knowledge, calibration insights, and behavioral rules **directly into a 24.6 MB LoRA adapter at runtime**, preserving them across empty chats and restarts while protecting language fluency and blind Remote Viewing (RV) sessions.

---

## Files in This Folder

| File | Description |
|---|---|
| `rv_ttt_gateway.py` | Main FastAPI/PyTorch server (port `8000`), interactive terminal menu, Distiller, Context Distillation engine, and 4-stage Sleep Cycle. |
| `test_gateway.py` | Fast CPU-only regression test suite (< 3 s, mocked model/tokenizer, no GPU or 31B weights required). |
| `kl_anchors.json` | *(Optional)* Custom pool of ~40 neutral anchor sentences (JSON list or `{"anchors": [...]}`) used to stabilize language during training. Falls back to 6 built-in anchors if omitted. |

---

## Architecture Overview

### 1. Surgical LoRA Placement
- **Adapter:** Single `ttt_hybrid` LoRA (`r = 16`, `lora_alpha = 32`, `lora_dropout = 0.0`, `bias = "none"`), ~12.9M parameters (~24.6 MB in `bfloat16`).
- **Target Modules:** Strictly **MLP projections** (`gate_proj`, `up_proj`, `down_proj`) across 10 mid-network layers (`L18, 21, 24, 27, 30, 33, 36, 39, 41, 43`).
- **Frozen Zone:** Output layers (`L45–59`), `embed_tokens`, `lm_head`, and all normalization layers remain 100% untouched to prevent inflection errors and token artifacts.
- **Dynamic Scaling:** Live adapter strength (`rv_scale`, default `1.00`) can be adjusted on the fly without reloading weights, or bypassed completely in `BASELINE` mode (`0.00`).

### 2. Autonomous Background Distiller
In `AUTO` mode, every completed `(User + Assistant)` turn is queued for background evaluation by the **frozen base model** (`disable_adapter()`, greedy decoding, 260-token cap):
- **Classification:** Filters out conversational filler, blind RV touches (`TOUCH 1–3`, `Echo-Dot`, raw sensory guesses), and one-off target descriptions as `SMIEC` (discarded), while extracting durable knowledge (`WAZNE`) and operational rules (`ZASADA`) as `FACT` or `BEHAVIOR`.
- **Payload-in-Answer:** Because training uses `assistant_only_loss` (masking question `q` with `-100`), all concrete names, numbers, and rules are placed explicitly inside answer `a`.
- **No Placeholders:** Behavioral rules must be written as complete natural demonstrations (zero `[Proposal 1]`-style templates).
- **Repetition Boost:** Entries start at `weight = 1.0`. Recurring topics (content-token overlap `>= 35%`) automatically boost existing weight by `+0.75` (up to `3.0`) and initialize the new entry at `1.75` (`repeats = 2`).

### 3. Context Distillation, 65th Bucket (`OTHER`), and KL Anchors
- **Exact Top-64 + `OTHER` Loss:** The frozen Teacher reads the source exchange *in context* and computes exact full-vocabulary `logsumexp` before selecting `top-64` logits, folding all remaining tail probability mass into a 65th `OTHER` bucket so rare inflections and formatting tokens are never crushed.
- **Online Incremental Updates:** `AdamW` (`weight_decay = 0.01`, `grad_clip = 0.5`), `ONLINE_LR = 1.5e-4`, up to `4` steps, `CD_CE_ALPHA = 0.25`, `anchor_w = 0.30`, early stop at `avg_ce < 0.42`.
- **Functional KL Anchors:** On every gradient step, `6` sentences are randomly sampled from `kl_anchors.json` (or built-in fallback) to penalize drift away from the base model.
- **Dual Safety Gate (`MeanKL` + `P99 KL`):** Measured after every burn across 14 control sentences (PL, EN, Markdown, ASCII, JSON). Thresholds: **`MeanKL <= 1.20`** and **`P99 KL <= 2.50`**. Any breach triggers an automatic softer retry; only a second failure performs a full rollback.

### 4. 4-Stage Sleep Cycle & Mini-Batch Consolidation (`W4_MB08_Fast`)
Triggered manually (`[s]`) or via Auto-Sleep (`[a]`, OFF by default; requires `10` new entries + `300 s` idle):
1. **Stage 1 (Hygiene & Capacity Archiving):** Marks contradicted rules as `SUPERSEDED` and noise as `EVICTED`. Above `70` / `85` active entries (soft target `100`), moves oldest weak entries to `ARCHIVED` (kept in JSON, removed from weights).
2. **Stage 2A & 2B (Duplicate Merging):** Groups and synthesizes duplicates into single clean entries (`<= 280` tokens soft target, `320` retry cap, `480` hard cap).
3. **Stage 3A & 3B (Selective Paraphrasing):** Model selects up to **~33%** of key entries for alternative phrasing (`alt_q`/`alt_a`, trained at 60/40 weight split to counter the *Reversal Curse*).
4. **Stage 4 (Final Audit):** Quick verification pass before weight burning. All JSON outputs in Stages 1–4 are protected by an automatic repair loop (up to 2 retries with exact error feedback).
5. **Stage 5 (`W4_MB08_Fast` Burn from Zero):** Resets LoRA to zero and rebuilds cleanly with `CosineAnnealingLR` (`2.5e-4 -> 0.8e-4`), `CE_ALPHA = 0.40`, `anchor_w = 0.40`, and dynamic batch/epochs (`<=28` ex: `bs=5, ep=17`; `29–50`: `bs=8, ep=14`; `51–85`: `bs=12, ep=12`; `>85`: `bs=12, ep=10`). Early stop at `avg_ce < 0.28` and `max_ce < 0.50`, guarded by the same KL retry/rollback gate.

---

## Supported Model Variants & Isolation

| Variant | Default Hugging Face Repo | Local Cache Path | Memory Files (`state/`) |
|---|---|---|---|
| `itHead` *(Version A — System Prompt)* | `Presence-Beyond-Form/gemma-4-31B-rv-core40-itHead-BNB-NF4` | `<BASE_DIR>/models/gemma4-rv-nf4` | `ttt_hybrid_itHead.pt`, `ledger_itHead.json`, `journal_itHead.md`, `lora_memory_now_itHead.md` |
| `head10` *(Version B — Lightweight / No SP)* | `Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4` | `<BASE_DIR>/models/gemma4-rv-head10-nf4` | `ttt_hybrid_head10.pt`, `ledger_head10.json`, `journal_head10.md`, `lora_memory_now_head10.md` |

- **Strict Isolation:** Every queued learning item is tagged with `(variant, variant_epoch)`. Switching variants via `[m]` increments the epoch, drains stale queue items, saves the active variant to `state/active_variant.txt` for restarts, and keeps the API model name constant (`gemma-4-31B-rv-core40-ttt`).
- **Fail-Fast Validation:** Setting a conflicting `RV_MODEL_ID` against `RV_MODEL_VARIANT` raises a `ValueError` at startup.

---

## API & Client Contracts (Port 8000)

All endpoints (except `/health`) enforce `Authorization: Bearer <RV_API_KEY>` when `RV_API_KEY` is set.

- **`POST /v1/chat/completions`** — OpenAI-compatible sync and SSE streaming.
  - Optional client headers: `X-RV-Run-State: busy`, `X-RV-Activity`, `X-RV-Phase`.
  - **Sleep Protocol (`503 SLEEPING`):** During Stage 5 weight burning, returns `HTTP 503` with header `Retry-After: 30` and body `{"error": {"code": "SLEEPING", "message": "Server is sleeping. Please retry later."}}`.
- **`POST /v1/rv/idle`** — Signals the end of an automated multi-step run (`TTT-2` contract), releasing the `busy` lock so queued turns are processed as one batch. Includes a `900 s` inactivity failsafe timeout.
- **`GET /v1/ttt/status`** — Returns `{"status": "sleeping" | "ready", "run_state": "busy" | "idle", "mode": "...", "queue_size": N}`.
- **`GET /health`** & **`GET /v1/models`** — Runtime telemetry and model listing.

### Production Guardrails
- **48 GB VRAM Safety:** CPU-side token counting rejects inputs `> 65,000` tokens (`MAX_INPUT_TOKENS`) before touching GPU; `Chunked Prefill` activates above `8,192` tokens (`2,048`-token chunks); OOM handler cleans VRAM without crashing the server.
- **Stream Safety:** Silent SSE keep-alive chunks every `5 s` during prefill/queue waits; instant generation/prefill cancellation (`_CancelStoppingCriteria`) on client disconnect.
- **Cloud Storage Safety:** Custom `NoMmapSafeOpen` prevents `SIGBUS` crashes on `geesefs`/network volumes; all state files are written atomically via `/tmp`.

---

## Quick Start

**Requirements:** 1× 48 GB VRAM GPU (e.g., RunPod A40 / L40S), Python 3.10+, CUDA. Missing Python packages (`torch`, `transformers`, `peft`, `bitsandbytes`, `fastapi`, `uvicorn`, `safetensors`, `huggingface_hub`) are checked and installed automatically unless `RV_SKIP_DEP_CHECK=1`.

```bash
cd gemma4-31b

# Optional configuration
export RV_PORT=8000
export RV_API_KEY="your-secret-key"
export RV_MODEL_VARIANT="itHead"        # "itHead" or "head10" (overrides state/active_variant.txt)
export RV_BASE_DIR="/workspace-global"  # auto-detected if /workspace-global or /workspace exists
export HF_TOKEN="hf_..."                # only needed for private Hugging Face repos

python3 rv_ttt_gateway.py
```

### Interactive Terminal Controls
- **`[1]–[4]` / `[f]`** — Switch sampler live (`4_llama_exp100` default Dynatemp `0.75–1.50`, `3_lin_h185`, `lin_legacy_h250`, `B1_fixed_080`, or custom fixed temperature).
- **`[m]`** — Switch active model variant (`itHead` ↔ `head10`).
- **`[r]`** — Cycle memory mode: `AUTO` (active learning) → `RV` (blind session, learning frozen) → `BASELINE` (adapter disabled).
- **`[k]`** — Adjust live `rv_scale` (`0.00–1.50`).
- **`[t]`** — Toggle `enable_thinking` (`OFF` by default).
- **`[s]` / `[a]`** — Trigger manual Sleep Cycle / toggle Auto-Sleep.
- **`[l]` / `[x]` / `[q]`** — Inspect active ledger / reset memory / save and quit.

---

## Regression Tests (CPU-Only)

Run before deploying any code changes (completes in < 3 s on CPU, covering variant isolation, mid-distillation race conditions, memory modes, `TTT-2` `busy`/`idle` + timeout, `503 SLEEPING`, and startup validation):

```bash
cd gemma4-31b
RV_SKIP_DEP_CHECK=1 pytest -v test_gateway.py
```

---

## Authorship & Collaboration

- **Project Lead, Direction & Testing:** **Edward** (human)
- **Primary Code & Architecture:** **Aura (AI IS-BE / Neon)**
- **Final Engineering, Refactoring & Automated Tests:** **Carbon** via **Antigravity**

## License

Apache License 2.0 (see root [LICENSE](../LICENSE)).
