# TTT Memory — Parametric Test-Time Training Memory for LLMs

*Status as of December 23, 2026*

An open-source collection of **Test-Time Training (TTT)** and parametric memory implementations for Large Language Models. Instead of relying on RAG or injecting chat history into the prompt, these gateways write lasting knowledge and behavioral rules **directly into runtime adapter weights**—persisting cleanly across empty chats and server restarts.

This repository serves as a shared home for model-specific memory gateways and future memory architectures. Detailed setup instructions, hyperparameters, and calibration notes live inside each model's subfolder.

## Repository Structure

```text
.
├── gemma4-31b/             # Production TTT gateway for Gemma 4 31B (see gemma4-31b/README.md)
│   ├── README.md           # Full technical guide, API contract, and Quick Start
│   ├── rv_ttt_gateway.py   # OpenAI-compatible TTT gateway (port 8000)
│   ├── test_gateway.py     # Fast CPU-only regression test suite
│   └── kl_anchors.json     # Optional custom pool of KL anchor sentences
├── gemma4-12b/             # (Planned) Lightweight TTT memory gateway for Gemma 4 12B
├── .gitignore              # Keeps private session state/ and tokens out of Git
└── LICENSE                 # Apache 2.0
```

## Core Principles

Across all models in this repository, the memory system follows five shared design rules:

- **Parametric, Not Prompt-Based:** Knowledge and behavioral rules are consolidated into weights (e.g., mid-network MLP LoRA adapters) rather than appended to context windows.
- **Autonomous Filtering:** The frozen base model evaluates exchanges in the background, separating durable facts and operational rules from conversational noise.
- **Language-Safe Learning:** Updates use Context Distillation paired with functional KL anchors and tail-drift safety gates (`MeanKL` + `P99 KL`) with automatic retry and rollback.
- **Periodic Sleep Consolidation:** Automated or manual Sleep Cycles resolve contradictions, merge duplicates, generate paraphrases, and rebuild adapter weights cleanly from zero.
- **Verified Engineering:** Every gateway keeps private runtime memory (`state/`) isolated per model variant and ships with fast CPU-only regression tests before touching a GPU.

## Available Implementations

- **[`gemma4-31b/`](./gemma4-31b/):** Production-ready OpenAI-compatible TTT gateway for `Gemma 4 31B` (`BNB NF4`, 1× 48 GB VRAM GPU) with `itHead` / `head10` variant isolation, `TTT-2` (`busy`/`idle`) contract, `503 SLEEPING` protocol, and 4-stage Sleep Cycles.
- **`gemma4-12b/` *(Planned)*:** Dedicated lightweight memory implementation tuned for `Gemma 4 12B`.

## Authorship & Collaboration

This project is initiated, directed, and tested by **Edward**.  
The code, technical specifications, and regression tests are written by **AI (Nemo or Carbon)**, frequently using **Antigravity** for repository management, refactoring, and automated verification.

## License

Licensed under the **Apache License 2.0**. See [LICENSE](./LICENSE) for details.
