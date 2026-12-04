<p align="center">
  <img src="Care2ClaimZA-LLM_logo_final.png" alt="Care2ClaimZA-LLM Logo" width="200" />
</p>

<h1 align="center">Care2ClaimZA-LLM</h1>
<p align="center"><b>Fine-Tuned Gemma 3 1B for South African Healthcare Triage & Medical Scheme Claim Adjudication</b></p>
<p align="center"><i>Clayton Baker — Department of Computer Science, University of the Western Cape</i></p>

---

#### Overview
**Care2ClaimZA-LLM** is an edge-deployable, non-diagnostic administrative triage and claim-adjudication prototype built on **`google/gemma-3-1b-pt`** using **PyTorch (`transformers` + `peft`, LoRA `r=8`, `bfloat16`)**:
1. **Stage 0 — Clinical Matcher & Emergency Guardrail**: Maps multilingual/code-switched South African symptom inputs to canonical body regions and surfaces emergency numbers (`112`, `10111`, `10177`, `Netcare 911`, `ER24`, and provincial lines) for high-severity cases.
2. **Task 1 — Multi-Turn Conversational Triage**: 3-turn LoRA adapter for South African patient intake and facility routing (`MAX_LEN=1024`).
3. **Task 2 — Claim Policy Classification**: Instruction-tuned LoRA adapter classifying claims into `In-Cover`, `Out-of-Cover`, or `Requires Pre-Auth`.
4. **Hybrid Pipeline**: Loads the base `Gemma 3-1B` model once and hot-swaps the `"task1"` and `"task2"` LoRA adapters end-to-end.

<p align="center">
  <img src="care2claim_architecture.png" alt="Care2ClaimZA-LLM Hybrid Architecture" width="100%" />
</p>

---

#### Repository Structure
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
├── requirements.txt                     # Python dependencies for Colab / local setup
├── LICENSE                              # MIT License
└── README.md
```

> **\*Adapter Tokenizer Note:** Both adapter folders exclude `tokenizer.json` (~33.4 MB) due to GitHub file-size limits. Load the unmodified base tokenizer via `AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")`. Complete adapter bundles (including `tokenizer.json`) will be hosted on Hugging Face Hub at a later stage.

---

#### Execution Environment & Setup
Install dependencies in Google Colab or a local Python environment via:
```bash
pip install -r requirements.txt
```

| Component | Specification |
| :--- | :--- |
| **Runtime & GPU** | Google Colab, Python 3.13, NVIDIA L4 (22.5 GB VRAM) |
| **Backend** | PyTorch + `transformers` + `peft` (`bfloat16`, gradient checkpointing) |
| **LoRA Setup** | `r=8`, `alpha=16`, `dropout=0.05` (`1,490,944` trainable params, `0.1489%` of backbone; `37.56 MB` / adapter) |
| **Sequence Caps** | `MAX_LEN=1024` (Task 1) / `MAX_LEN=512` (Task 2) |

---

#### Key Results (PyTorch, NVIDIA L4)
Full training logs, per-class reports, and ablation outputs are available in `Care2ClaimLLM-ZA.ipynb` and the accompanying paper.

<p align="center">
  <img src="care2claim_results_overview_v2.png" alt="Care2ClaimZA-LLM Benchmark & Edge Footprint Overview" width="100%" />
</p>

- **Task 1 (Unseen Test, `n=14`, `MAX_LEN=1024`)**: `0.9851` ROUGE-1 | `0.9895` Semantic Similarity (`all-MiniLM-L6-v2`), vs. `0.0723` / `0.3488` Zero-Shot.
- **Task 2 (Unseen Test, `n=30`)**:
  - **TF-IDF (1–3g) + Logistic Regression**: `93.33%` Acc (`0.9327` w-F1)
  - **`Nguni-XLMR-large` (355M)**: `90.00%` Acc (`0.8977` w-F1)
  - **`AfroXLMR-base` (270M)**: `70.00%` Acc (`0.6992` w-F1)
  - **`Gemma 3-1B` PyTorch LoRA (`r=8`)**: `46.67%` Acc (`0.4462` w-F1)
  - **`AfroXLMR-large` (550M)**: `33.33%` Acc (`0.1667` w-F1)
  - **`Gemma 3-1B` Zero-Shot**: `3.33%` Acc (`0.0556` w-F1)
- **End-to-End Edge Footprint (`7A-Bench`)**: `1.87 GB` `bfloat16` weights (`37.56 MB` per adapter), **`1.94 GB` peak VRAM** (`1.96 GB` reserved), **`4.16 s`** end-to-end latency (fits under a `4.00 GB` edge ceiling).

---

#### Planned Improvements (Future Work)
- **Replace Regex Stage 2 Extraction with Constrained Schema Parsing:** Fall back to raw patient symptom turns instead of generic placeholders so emergency context always reaches Task 2.
- **Normalise & Fuzzy-Match Regional Inputs:** Case-fold and fuzzy-match province and suburb names before emergency-line lookup to prevent silent Gauteng fallbacks.
- **Post-Process & Constrain Stage 1 Decoding:** Strip stray trailing non-Latin/emoji artifacts and enforce clean turn-end stopping criteria.
- **Adopt `Nguni-XLMR-large` / Retrieval-Grounded Policy Adjudication:** Pair `Nguni-XLMR-large` (`90.0%` accuracy) with live CMS/scheme PDF indexing to resolve `In-Cover` vs. `Requires Pre-Auth` plan-tier ambiguity.
- **Expand Clinician-Audited Multilingual Benchmarks:** Scale beyond the synthetic splits (`n=14` / `n=30`) with human clinician review across all 11 official South African languages and traditional medicine safety checks.

---

#### Citation
If you use this repository, dataset splits, or LoRA adapters in your research, please cite:
```bibtex
@misc{baker2027care2claimza,
  author       = {Baker, Clayton K.},
  title        = {Care2ClaimZA-LLM: Fine-Tuned Gemma 3 1B for South African Healthcare Triage and Medical Scheme Claim Adjudication},
  year         = {2027},
  institution  = {Department of Computer Science, University of the Western Cape},
  howpublished = {\url{https://github.com/baker-ck/Care2ClaimZA-LLM}}
}
```

#### Safety & License
- **Non-Diagnostic & Synthetic**: Administrative guidance only; trained and evaluated strictly on de-identified synthetic South African medical scheme data in alignment with POPIA.
- **License**: Released under the [MIT License](LICENSE).
