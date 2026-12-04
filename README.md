<p align="center">
  <img src="Care2ClaimZA-LLM_logo_final.png" alt="Care2ClaimZA-LLM Logo" width="200" />
</p>

<h1 align="center">Care2ClaimZA-LLM</h1>
<p align="center"><b>Fine-Tuned Gemma 3 1B for South African Healthcare Triage & Medical Scheme Claim Adjudication</b></p>
<p align="center"><i>Clayton Baker — Department of Computer Science, University of the Western Cape</i></p>

---

## Overview
**Care2ClaimZA-LLM** is an edge-deployable, non-diagnostic administrative triage and claim-adjudication prototype built on **`google/gemma-3-1b-pt`** using **PyTorch (`transformers` + `peft`, LoRA `r=8`, `bfloat16`)**:

1. **Stage 0 — Clinical Matcher & Emergency Guardrail**: Maps multilingual/code-switched South African symptom inputs to canonical body regions and surfaces emergency numbers (`112`, `10111`, `10177`, `Netcare 911`, `ER24`, and provincial lines) for high-severity cases.
2. **Task 1 — Multi-Turn Conversational Triage**: 3-turn LoRA adapter for South African patient intake and facility routing (`MAX_LEN=1024`).
3. **Task 2 — Claim Policy Classification**: Instruction-tuned LoRA adapter classifying claims into `In-Cover`, `Out-of-Cover`, or `Requires Pre-Auth`.
4. **Hybrid Pipeline**: Loads the base `Gemma 3-1B` model once and hot-swaps the `"task1"` and `"task2"` LoRA adapters end-to-end.

<p align="center">
  <img src="care2claim_architecture.png" alt="Care2ClaimZA-LLM Hybrid Architecture" width="100%" />
</p>

---

## Repository Structure
```text
Care2ClaimZA-LLM/
├── adapters/
│   ├── care2claim_t1_pt_lora_adapter/   # Task 1 LoRA weights & config*
│   └── care2claim_t2_pt_lora_adapter/   # Task 2 LoRA weights & config*
├── data/
│   ├── raw/                             # Synthesized raw JSONL datasets
│   └── splits/                          # 80/10/10 train/val/test JSONL splits
├── predictions/                         # Saved model predictions (JSONL)
├── care2claim_architecture.png          # Hybrid dual-adapter architecture diagram
├── care2claim_results_overview_v2.png   # Summary benchmark & edge-footprint chart
├── Care2ClaimZA-LLM_datacard.pdf        # Dataset governance specification
├── Care2ClaimZA-LLM_logo_final.png      # Project logo
├── Care2ClaimLLM-ZA.ipynb               # Full PyTorch training, baselines & demo notebook
├── capstone-proposal-deeply-baked.pdf   # Technical capstone proposal
├── LICENSE                              # MIT License
└── README.md
