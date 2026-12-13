# Legal fine-tuning kit: Qwen3.8-27B / Qwen4-35B-A3B

Fine-tunes a current open-weight model (Apache 2.0) for **contract review and
grounded legal reading**: find the clause, quote it word for word, and say
"Not found" instead of inventing language when it isn't there. Then it measures
the result against the untouched base model on held-out contracts and LegalBench.

Everything except the GPU-specific parts was run end to end on CPU with tiny
random models of the *same architectures* (see "What has been tested").

---

## 1. Which model, and why (as of December 2026)

| Model | Size | License | Fine-tunable on | Verdict |
|---|---|---|---|---|
| Kimi K3.1 Pro, GLM-5.3, DeepSeek V4.1 | 750B–1T+ MoE | mixed / custom | multi-node GPU cluster | Top open scores, but impractical to fine-tune |
| GLM-Legal (Z.ai, Oct 2026) | built on GLM-5.3-Flash | unclear | n/a | Legal-specific, but most sources say API-by-application, no public weights |
| **Qwen3.8-27B** | 27B dense | Apache 2.0 | **1× 80 GB GPU (QLoRA)** | **Default.** Mature tooling, all weights active |
| **Qwen4-35B-A3B** | 35B MoE, 3B active | Apache 2.0 | 1× H200 141 GB (bf16 LoRA) | Alternative. Released Dec 4; trains and serves much faster |

"Best" is settled empirically in step 5: both bases are scored on your eval
suite before any training, and you fine-tune the winner.

Model ids in `configs/` were taken from the release announcements; `preflight.py`
confirms the repo exists and prints its license before you spend GPU time.

## 2. What the training data teaches

Built by `prep_data.py` from **CUAD v1** (The Atticus Project, 510 commercial
contracts, 13k+ lawyer annotations over 41 clause types, CC BY 4.0). CUAD's
official split is kept: 408 contracts for training, 102 never seen in training.

| Example type | Count | Teaches |
|---|---|---|
| Clause present → verbatim quotes | 3,142 | find and quote the exact language |
| Clause absent → `Not found in this excerpt.` | 2,519 | refuse instead of inventing |
| Checklist → JSON `{clause type: [quotes]}` | 2,519 | multi-issue review in one pass, machine-readable |

8,180 examples, about 22.6M tokens, excerpts of about 2.5k tokens each. All 41
clause types are covered: governing law, change of control, anti-assignment, cap
on liability, non-compete, IP ownership, termination for convenience, and so on.

Optional additions:
- `--extras casehold`: CaseHOLD case-law holding selection (U.S. opinions, via LexGLUE).
- `--custom my_examples.jsonl`: your own examples, one `{"messages": [...]}` per line
  (system and user turns, then the ideal assistant answer). A few hundred good examples of
  *your* review style matter more than anything else here. See section 6 first.

**Decontamination.** LegalBench has 38 tasks built from CUAD clauses. Training on
CUAD therefore overlaps them by construction, so `evaluate.py` reports those
`cuad_*` tasks separately and keeps them out of the headline score. With
`--hf-decontam`, prep also counts the overlap. `--decontam drop` removes overlapping
excerpts entirely, at the cost of training data.

## 3. Steps

**0. Optional: smoke test anywhere, CPU, about 2 minutes, no downloads beyond pip and git**
```bash
git clone --depth 1 https://github.com/TheAtticusProject/cuad cuad
git clone --depth 1 https://github.com/HazyResearch/legalbench legalbench
pip install -r requirements.txt && ./smoke_test.sh cuad legalbench
```

**1. Rent a GPU.** For the default config: 1× H100 80 GB or A100 80 GB (a 48 GB
L40S works with `--set training.max_length=4096`). For Qwen4-35B-A3B: 1× H200, or
2× H100 with `device_map: auto` uncommented in its config. That splits the model's layers
across the GPUs; run it with plain `python`, not `accelerate launch`, which would copy the
whole model onto each GPU. Any provider with a Linux image and CUDA 12+.

**2. Set up** (on the GPU machine, inside this folder)
```bash
./setup_gpu.sh                      # two venvs + clones CUAD and LegalBench
hf auth login                       # only if the model repo asks you to accept terms
```

**3. Build the dataset**
```bash
.venv-train/bin/python prep_data.py --cuad cuad --legalbench legalbench --out data \
    --hf-decontam --extras casehold
```

**4. Preflight** (no weights loaded; fails loudly on a wrong model id, missing LoRA targets, too little VRAM)
```bash
.venv-train/bin/python preflight.py configs/qwen3.8-27b.yaml
.venv-train/bin/python preflight.py configs/qwen4-35b-a3b.yaml
```

**5. Baseline bake-off: score both base models first**
```bash
.venv-eval/bin/python evaluate.py --model Qwen/Qwen3.8-27B   --name qwen3.8-27b-base
.venv-eval/bin/python evaluate.py --model Qwen/Qwen4-35B-A3B --name qwen4-35b-a3b-base
.venv-eval/bin/python compare_results.py results/qwen3.8-27b-base.json results/qwen4-35b-a3b-base.json
```
Pick the base with the better CUAD and LegalBench numbers. `--max-per-task 200` (the
default) keeps a full LegalBench pass to well under an hour per model on vLLM.

**6. Train**
```bash
.venv-train/bin/python train.py configs/qwen3.8-27b.yaml --max-steps 30   # 10-min trial: loss should fall
.venv-train/bin/python train.py configs/qwen3.8-27b.yaml                  # full run, resumable with --resume
```

**7. Evaluate the fine-tuned model and compare**
```bash
.venv-eval/bin/python evaluate.py --model Qwen/Qwen3.8-27B --adapter runs/qwen3.8-27b-legal/final --name qwen3.8-27b-legal
.venv-eval/bin/python compare_results.py results/qwen3.8-27b-base.json results/qwen3.8-27b-legal.json --md results/report.md
```

For Qwen4-35B-A3B, merge first (step 8) and evaluate the merged folder with
`--model merged/...`. Its LoRA covers the fused MoE experts, which vLLM's adapter
loading may not support.

**8. Merge and serve**
```bash
.venv-train/bin/python merge_adapter.py --base Qwen/Qwen3.8-27B --adapter runs/qwen3.8-27b-legal/final --out merged/qwen3.8-27b-legal
.venv-eval/bin/vllm serve merged/qwen3.8-27b-legal --max-model-len 32768     # OpenAI-compatible API
```
For a laptop or desktop, convert `merged/...` to GGUF with llama.cpp's
`convert_hf_to_gguf.py` and quantize it (Q4_K_M ≈ 16 GB for 27B). It then runs in
Ollama or LM Studio. Use the system prompt in `legalft/common.py`, which is the one the model was trained with.

### No GPU? Train a small model on a 16 GB Mac

[`mac/README.md`](mac/README.md) has a version of the pipeline for a 16 GB Apple Silicon
Mac using [Soup](https://github.com/MakazhanAlpamys/Soup) with Apple's MLX: Gemma 3 4B
(or Qwen3 8B), the same contract data with shorter excerpts, and the same scoring. It's
good for learning the workflow and prototyping locally before paying for a GPU.

## 4. Time and cost (estimates, not measured)

| | Qwen3.8-27B QLoRA, 1× H100 | Qwen4-35B-A3B bf16 LoRA, 1× H200 |
|---|---|---|
| Training, 1 epoch, ~22.6M tokens | roughly 4–8 h | roughly 1–3 h |
| Each eval run (CUAD + LegalBench) | ~30–60 min | ~15–30 min |

At typical rental prices of a few dollars per GPU-hour, the whole job (two baselines,
one training run, one final eval) should cost tens of dollars. Check current prices.

## 5. Reading the results

`compare_results.py` prints:

| Metric | Good direction | Why it matters |
|---|---|---|
| Clause quote F1 | ↑ | finds the right language (CUAD's Jaccard ≥ 0.5 matching rule) |
| Clause found when present | ↑ | misses are the costly error in review |
| False alarm when absent | ↓ | flags a clause that isn't there |
| **Fabricated quotes** | ↓ | "quotes" that do not appear in the document: the hallucination you most need to catch |
| LegalBench headline (excl. `cuad_*`) | roughly unchanged or ↑ | regression check on general legal reasoning |

If the LegalBench headline drops by more than about 2 points, the model is
over-specializing. Rerun with `--set training.learning_rate=5e-5`, or with fewer steps
(`training.max_steps`), or mix in general data via `--custom`.

## 6. Confidentiality: read before adding your own documents

- Client documents are confidential (ABA Model Rule 1.6). Training on rented
  cloud GPUs sends them to that provider. Use a provider with a data-processing
  agreement, or your own hardware, and delete the machine's disk afterwards.
- A fine-tuned adapter can **memorize and regurgitate** training text. Treat an
  adapter trained on client material as client material: never upload it to a
  public Hugging Face repo, and don't share it outside the firm.
- Public data (CUAD, CaseHOLD, LegalBench) carries none of these concerns.

## 7. Limitations

- Fine-tuning teaches **behavior** (quote exactly, admit absence, use a format), not
  reliable legal knowledge. For case-law questions, pair the model with retrieval
  over real sources and verify every citation. Never file model-generated
  citations unchecked.
- CUAD is U.S. commercial contracts (SEC EDGAR filings). Other jurisdictions or
  document types need your own examples.
- Not run on a GPU yet (see below). 4-bit loading, the fast Gated-DeltaNet kernels
  and vLLM are checked by `preflight.py` / step 6's trial run on the GPU machine.
- Hugging Face was unreachable where this kit was built, so three paths that need it
  were written against the documented dataset layouts but not executed: `--extras casehold`,
  `--hf-decontam`, and LegalBench test sets beyond the 16 shipped in its GitHub repo. Each
  fails soft with a warning. If LegalBench prints many skipped tasks, the headline score
  covers only the tasks that loaded, and the results file lists the skipped ones with the reason.

## 8. What has been tested

On CPU (no GPU, no model download), with transformers 5.27.1, TRL 1.20.0, PEFT 0.22.0, torch 2.15.0:
- `prep_data.py` on the real CUAD data: every gold quote verified to appear verbatim in its
  excerpt, and every checklist answer is valid JSON.
- `train.py` on tiny random models of the Qwen3.5-style dense architecture and the Qwen4 MoE
  architecture. LoRA attaches to every listed projection, and on the MoE model to the fused
  routed experts. Answer-only loss masking is consistent: no prompt/answer boundary warning.
  A short training run teaches the tiny model the answer format.
- `evaluate.py` scorers: unit tests, plus an oracle check (gold answers in → perfect
  scores out, incl. LegalBench's official metrics).
- `merge_adapter.py`, `compare_results.py`, `preflight.py`.

## Files

| File | Purpose |
|---|---|
| `prep_data.py` | builds `data/train.jsonl`, `val.jsonl`, `cuad_eval.jsonl`, `manifest.json` |
| `train.py` | LoRA/QLoRA SFT (TRL), answer-only loss |
| `evaluate.py` | CUAD held-out + LegalBench; vLLM or transformers backend |
| `compare_results.py` | base-vs-fine-tuned table |
| `merge_adapter.py` | merge LoRA into the base for serving |
| `preflight.py` | checks config vs the real model before training |
| `configs/*.yaml` | model, LoRA and training settings |
| `legalft/common.py` | prompt formats + system prompt (shared by all steps; use it when serving) |
| `smoke_test.sh`, `tests/` | CPU end-to-end test, scorer tests |
| `mac/` | 16 GB Mac setup: Soup configs and runbook |
| `scripts/to_soup.py`, `scripts/eval_mlx.py` | convert data to Soup's chat format; CUAD eval with mlx-lm on a Mac |

## Data credits

- CUAD: Hendrycks, Burns, Chen, Ball, *CUAD: An Expert-Annotated NLP Dataset for Legal
  Contract Review*, NeurIPS 2021. CC BY 4.0. Keep this attribution if you
  redistribute the data or a model trained on it.
- LegalBench: Guha et al., *LegalBench: A Collaboratively Built Benchmark for Measuring
  Legal Reasoning in Large Language Models*, 2023. Per-task licenses; see its repo.
- CaseHOLD: Zheng et al., *When Does Pretraining Help?*, ICAIL 2021.
