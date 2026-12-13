# Training on a 16 GB Apple Silicon Mac (Soup + MLX)

A small-model version of the main kit for a 16 GB MacBook (M1 or newer). It
uses [Soup](https://github.com/MakazhanAlpamys/Soup)'s MLX backend, the same
CUAD contract-review data with shorter excerpts, and the same scoring, so the
results compare directly with the GPU runs.

**What to expect.** 16 GB cannot train the 27B model, because macOS and your apps
leave roughly 9–11 GB. This setup fine-tunes a **4B model** (or, as a stretch, 8B).
It is for learning the workflow and measuring whether fine-tuning helps on contract
review. A fine-tuned 4B model will be clearly weaker than the 27B one.

| Config | Model | Mac | Memory use | License |
|---|---|---|---|---|
| `soup-gemma3-4b.yaml` (**default**) | Gemma 3 4B, 4-bit | M1 or newer | comfortable | Gemma Terms of Use (commercial use allowed under Google's policy) |
| `soup-qwen3-8b.yaml` (stretch) | Qwen3 8B, 4-bit | M2 or newer | tight: quit other apps | Apache 2.0 |

Both are tuned versions of Soup's built-in 16 GB recipes (`gemma3-4b-sft-mlx`,
`qwen3-8b-sft-mlx`): batch size 1 with gradient accumulation, one epoch, gradient
checkpointing, and examples capped at 2,048 tokens.

## Steps

Run everything from the repository folder. Plug in the power adapter.

**1. Install** (Python 3.11–3.13; needs about 15 GB of free disk)
```bash
git clone https://github.com/jamesjyoon/finetuning_legal_contracts && cd finetuning_legal_contracts
git clone --depth 1 https://github.com/TheAtticusProject/cuad cuad
python3 -m venv .venv-mac && source .venv-mac/bin/activate
pip install "soup-cli[mlx]==0.78.1"
```

**2. Build the data** (seconds): shorter excerpts (about 1,000 tokens each), then a
1,500-example subset in Soup's chat format
```bash
python prep_data.py --cuad cuad --out data_mac --chunk-chars 3000 --overlap 300 --checklist-size 6 --eval-items 300
python scripts/to_soup.py data_mac/train.jsonl data_mac/soup_train.jsonl --max-examples 1500 --max-tokens 2048
soup data validate data_mac/soup_train.jsonl --format chatml
soup train --config mac/soup-gemma3-4b.yaml --dry-run      # should end with "Config valid. Ready to train!"
```

**3. Score the untouched base model first** (about 10–40 min; downloads ~3 GB once)
```bash
python scripts/eval_mlx.py --model mlx-community/gemma-3-4b-it-4bit --name gemma3-4b-base --limit 150
```

**4. Trial run (about 5–10 min).** Train on 64 examples to check memory before the full run:
```bash
python scripts/to_soup.py data_mac/train.jsonl data_mac/soup_train.jsonl --max-examples 64 --max-tokens 2048
soup train --config mac/soup-gemma3-4b.yaml
```
Watch Activity Monitor → Memory: memory pressure should stay green or yellow.
If it turns red, see Troubleshooting before continuing.

**5. Full run.** Rebuild the 1,500-example file and train. Rough estimate: 1–4 hours for
Gemma 3 4B, about twice that for Qwen3 8B. The estimate is unmeasured and depends on the chip.
```bash
python scripts/to_soup.py data_mac/train.jsonl data_mac/soup_train.jsonl --max-examples 1500 --max-tokens 2048
soup train --config mac/soup-gemma3-4b.yaml
```

**6. Evaluate the fine-tuned model and compare**
```bash
python scripts/eval_mlx.py --model mlx-community/gemma-3-4b-it-4bit --adapter runs/mac-gemma3-4b --name gemma3-4b-legal --limit 150
python compare_results.py results/gemma3-4b-base.json results/gemma3-4b-legal.json
```
The key metrics, as in the main README: **fabricated quotes** and **false alarms**
should fall, and **quote F1** and **clause found when present** should rise.

**7. Use it**
```bash
soup chat --model runs/mac-gemma3-4b
```
Paste a contract excerpt and ask, for example: *Does this excerpt contain language about
"Governing Law"? Quote every relevant passage verbatim.* The model was trained with the
system prompt in `legalft/common.py`, so it works best with that prompt. For merging or
export (`soup merge`, `soup export --format gguf` for Ollama), see Soup's docs for the
MLX specifics.

For Qwen3 8B, use `mac/soup-qwen3-8b.yaml`, `--model mlx-community/Qwen3-8B-4bit`
and `--adapter runs/mac-qwen3-8b` in the commands above.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Memory pressure red, beachballing, heavy swap | Quit browsers and other apps; use Gemma 3 4B instead of Qwen3 8B; or shorten examples: rebuild with `--chunk-chars 2200` and `--max-tokens 1536`, and set `data.max_length: 1536` in the config |
| Training crashes with an out-of-memory error | Same as above |
| Loss does not fall in the trial | Check the data step printed ~1,500 valid rows; try `lr: 2e-4` |
| Eval is slow | Lower `--limit` (100 items still shows the trend) |

## What was tested

Without a Mac (on Linux, MLX's CPU build):
- Soup 0.78.1 validated the converted data (1,500/1,500 rows) and both configs
  (`--dry-run`: "Config valid. Ready to train!").
- mlx-lm 0.32 trained a LoRA adapter on the converted chat data (answer-only loss) with
  a tiny test model.
- `eval_mlx.py` scored the base model and the adapter, and `compare_results.py` compared them.

The real Gemma/Qwen downloads and Soup's training run on Apple Silicon could not be run
here. The trial run in step 4 is the check.

## Privacy

Everything above runs locally. Your documents never leave the Mac, which makes it a
reasonable place to experiment with your own examples (`prep_data.py --custom`, see the
main README). Treat an adapter trained on client material as client material.
