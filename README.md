<p align="center">
  <img src="Care2ClaimZA-LLM_logo_final.png" alt="Care2ClaimZA-LLM Logo" width="200" />
</p>

<h1 align="center">Care2ClaimZA-LLM</h1>
<p align="center"><b>A Low-Resource Hybrid Healthcare Decision Guide for Symptom and Medical Aid Coverage Navigation in South Africa</b></p>
<p align="center"><i>Clayton K. Baker — Department of Computer Science, University of the Western Cape</i></p>

---

#### Overview
**Care2ClaimZA-LLM** is an edge-deployable, proof-of-concept non-diagnostic administrative triage and medical aid coverage guide built on **`google/gemma-3-1b-pt`** using **PyTorch (`transformers` + `peft`, rank-8 LoRA, `bfloat16`)**:
1. **Stage 0 — Vernacular Normalisation, Clinical Matcher & Bright-Line Guardrail**: Maps multilingual and code-switched South African symptom inputs across 11 official spoken languages and urban slang onto 9 canonical body regions and 3 triage categories using character/word $n$-gram TF-IDF (1–3g) and RapidFuzz matching. High-pain ($\ge 8/10$) or acute emergency inputs immediately surface national emergency numbers (`112`, `10111`, `10177`, `Netcare 911`, `ER24`) and provincial EMS links.
2. **Stage 1 (Task 1) — Multi-Turn Conversational Triage**: A 3-turn LoRA adapter (`MAX_LEN=1024`) that gathers age, gender, medical scheme and plan option, suburb or province, and pain severity (0–10) to deliver non-diagnostic triage guidance and facility routing.
3. **Stages 2 & 3 (Task 2) — Payload Extraction & Statutory Policy Adjudication**: Parses the scheme, plan tier, and clinical scenario, then hot-swaps to the Task 2 LoRA adapter (`MAX_LEN=512`, deterministic greedy decoding) to classify claims into `In-Cover`, `Out-of-Cover`, or `Requires Pre-Auth` under Prescribed Minimum Benefit (PMB) and Designated Service Provider (DSP) rules.
4. **Single-Backbone Dual-Adapter Pipeline**: Loads `Gemma 3-1B` once in `bfloat16` (`1.87 GB`) and hot-swaps the `"task1"` and `"task2"` LoRA adapters (`37.56 MB` each) end-to-end.

<p align="center">
  <img src="care2claim_architecture-v2.png" alt="Care2ClaimZA-LLM Hybrid Architecture" width="100%" />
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
├── care2claim_architecture-v2.png       # Consolidated dual-adapter architecture diagram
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

- **Task 1 — Multi-Turn Conversational Triage (Unseen Test, `n=14`, `MAX_LEN=1024`)**:
  - **`Gemma 3-1B` PyTorch LoRA (`r=8`)**: `0.9851` ROUGE-1 | `0.9714` ROUGE-2 | `0.9851` ROUGE-L | `0.9807` BLEU-2 | `0.9895` Semantic Similarity (`all-MiniLM-L6-v2`)
  - **`Gemma 3-1B` Zero-Shot**: `0.0723` ROUGE-1 | `0.0061` ROUGE-2 | `0.0548` ROUGE-L | `0.0075` BLEU-2 | `0.3488` Semantic Similarity
  - **`InkubaLM-0.4B` (0.4B)**: `0.1071` ROUGE-1 (`0.0567` ROUGE-2, `0.0973` ROUGE-L) with LoRA vs. `0.0463` ROUGE-1 Zero-Shot
  - **Lexical Normalisation Ablation**: Retaining raw code-switched inputs (`-Norm`) achieves `0.9895` semantic similarity and `4/4` (`100.00%`) Stage 0 dialect region matching, whereas inference-time lexical substitution (`+Norm`) drops similarity to `0.9251` and region matching to `3/4` (`75.00%`).
- **Task 2 — Statutory Policy Classification (Unseen Test, `n=30`)**:
  - **TF-IDF (1–3g) + Logistic Regression**: `93.33%` Acc (`0.9327` w-F1) — `1.00` recall on `Out-of-Cover` and `Requires Pre-Auth`
  - **`Nguni-XLMR-large` (355M)**: `90.00%` Acc (`0.8977` w-F1) — `1.00` recall on `Out-of-Cover` and `Requires Pre-Auth`
  - **`AfroXLMR-base` (270M)**: `70.00%` Acc (`0.6992` w-F1)
  - **`Gemma 3-1B` PyTorch LoRA (`r=8`)**: `46.67%` Acc (`0.4462` w-F1)
  - **`AfroXLMR-large` (550M)**: `33.33%` Acc (`0.1667` w-F1; collapsed to single majority class)
  - **`Gemma 3-1B` Zero-Shot**: `3.33%` Acc (`0.0556` w-F1)
- **End-to-End Edge Footprint**: `1.87 GB` `bfloat16` weights (`37.56 MB` per adapter), **`1.94 GB` peak VRAM allocated** (`1.96 GB` reserved), **`4.16 s`** end-to-end latency — leaving `2.06 GB` headroom beneath a `4.00 GB` edge deployment ceiling.

---

#### Planned Improvements (Future Work)
- **Replace Regex Stage 2 Extraction with Constrained Schema Parsing:** Fall back to raw patient symptom turns instead of generic placeholders so emergency context always reaches Task 2.
- **Case-Fold & Fuzzy-Match Regional Inputs:** Normalise province and suburb strings before emergency-line lookup to prevent silent Gauteng fallbacks.
- **Strip Trailing Decoding Artefacts in Stage 1:** Post-process generated triage turns to remove stray trailing tokens and enforce clean word boundaries.
- **Couple `Nguni-XLMR-large` with Live CMS & Scheme PDF Retrieval:** Pair `Nguni-XLMR-large` (`90.00%` accuracy) with live Council for Medical Schemes (CMS) and scheme PDF indexing to resolve `In-Cover` vs. `Requires Pre-Auth` plan-tier ambiguity.
- **Expand Clinician-Audited Multilingual Benchmarks:** Secure consented, clinician-audited datasets under POPIA across all 12 official South African languages, including South African Sign Language (SASL) and traditional medicine safety checks.

---

#### Citation
If you use this repository, dataset splits, or LoRA adapters in your research, please cite:
```bibtex
@misc{baker2027care2claimza,
  author       = {Baker, Clayton K.},
  title        = {Care2ClaimZA-LLM: A Low-Resource Hybrid Healthcare Decision Guide for Symptom and Medical Aid Coverage Navigation in South Africa},
  year         = {2027},
  institution  = {Department of Computer Science, University of the Western Cape},
  howpublished = {\url{https://github.com/baker-ck/Care2ClaimZA-LLM}}
}
```

#### Safety & License
- **Non-Diagnostic & Synthetic**: Administrative decision-support only under human clinician oversight; trained and evaluated strictly on de-identified synthetic South African medical scheme data in compliance with POPIA.
- **License**: Released under the [MIT License](LICENSE).
