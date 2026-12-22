# SahilGPT (SGPT)

SGPT is a **122.7M-parameter decoder-only language model** I trained from scratch on **500M English FineWeb-Edu tokens** using a single rented RTX 4090. This repo contains the model, data preparation, training, text generation, and evaluation code. The checkpoint is a base model that continues a text prompt.

[Hugging Face model card](https://huggingface.co/sahilbasera/SahilGPT-122M-Base) · [Download the 500M checkpoint (491 MB)](https://huggingface.co/sahilbasera/SahilGPT-122M-Base/resolve/main/sgpt-500m-base.weights.pt?download=true)

[Model specs](#model-specs) · [Training results](#training-results) · [Repo structure](#repo-structure) · [Quickstart](#quickstart) · [Reproduce pretraining](#reproduce-pretraining)

## Model specs

| Setting | SGPT |
|---|---|
| Parameters | 122,702,592 trainable parameters, initialized from scratch |
| Transformer | 12 decoder blocks, hidden width 768 |
| Attention | Dense causal multi-head self-attention, 12 heads × 64 dimensions, masked at document boundaries |
| Position and normalization | RoPE on queries and keys, RMSNorm before attention and the MLP, plus a final RMSNorm |
| Feed-forward network | SwiGLU, intermediate width 2,048 |
| Tokenizer | SmolLM2 byte-level BPE, 49,152 tokens |
| Embeddings | Tied input embedding table and output projection |
| Context length | 2,048 tokens |
| Training data | English FineWeb-Edu `sample-10BT`, sampled from a pinned revision with seed 42 |
| Training checkpoints | 100M, ~250M, and 500M cumulative training tokens |
| Loss | Mean next-token cross-entropy over scored tokens, with document transitions and padding masked |
| Optimizer | AdamW, linear warmup and cosine decay, global gradient clipping at 1.0 |
| Effective batch | One 2,048-token block per microbatch, up to 16 microbatches (32,768 token positions) per optimizer update |
| Hardware and precision | One NVIDIA RTX 4090 on Runpod, BF16 mixed precision |
| Recorded training time | ~38 min to 100M, then ~2 hr 24 min to 500M, about **3 hr 2 min** total |
| Estimated compute cost | **~$2.73** at $0.90/hr for the recorded training time |
| Final checkpoint file | ~491 MB for the 500M weights, model config, and step metadata |

The cost estimate covers the two training stages. It excludes storage, idle Pod time, data preparation, and earlier experiments. The tokenizer and training data come from pinned revisions. [Tokenizer manifest](tokenizer/smollm2/download_manifest.json) · [FineWeb-Edu source](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

## Training results

![Training and validation cross-entropy at 100M, 250M, and 500M tokens. Validation loss falls from 4.1121 to 3.7125 to 3.4839.](evaluation/results/pretraining-loss.png)

| Cumulative training tokens | Training loss | Validation loss |
|---:|---:|---:|
| 100M | 4.0834 | 4.1121 |
| ~250M | 3.6723 | 3.7125 |
| 500M | 3.4924 | **3.4839** |

Training loss is the scored-token-weighted mean over the preceding 100 optimizer updates. All three validation losses use the same 938 held-out documents (968,068 tokens including EOS). The 250M and 500M checkpoints are from a single continuation run initialized with the 100M weights.

### Prompt evaluation

| Checkpoint | Two-choice ranking | Free generation, strict answer match |
|---|---:|---:|
| 100M | 22/40 (55%) | 0/32 |
| 500M | 28/40 (70%) | 0/32 |

Two-choice ranking compares the average token log probability of each candidate completion. Free generation uses greedy decoding on the 32 questions that have short-answer targets across arithmetic, logic, facts, and reading comprehension. The grader matches the first answer phrase against accepted responses. These are small, project-specific checks.

For example, the 500M checkpoint ranked `15` above `14` for the prompt `8 + 7 =`. Given the prompt alone, both checkpoints generated `1000000`. [100M report](evaluation/results/sgpt-100m-base-v2.json) · [500M report](evaluation/results/sgpt-500m-base-v2.json)

## Repo structure

| Folder | What to look for |
|---|---|
| [`model/`](model/) | Model configuration, Transformer blocks, attention, and SwiGLU in [`transformer.py`](model/transformer.py) |
| [`data/`](data/) | FineWeb-Edu sampling, tokenization, block packing, and the shard loader |
| [`training/`](training/) | Pretraining loop, gradient accumulation, learning rate schedule, and checkpoint save and resume |
| [`inference/`](inference/) | Load a checkpoint and generate a text continuation |
| [`evaluation/`](evaluation/) | Eval runner, versioned prompt suites, raw model responses, and the loss plot |
| [`tokenizer/`](tokenizer/) | Download and verify the pinned SmolLM2 tokenizer |

## Quickstart

Clone or download this repository and open a terminal in its root folder. Generation and evaluation can run on CPU.

### 1. Install dependencies

Create a virtual environment with Python 3.11.

```bash
python -m venv .venv
```

Activate it on macOS or Linux with `source .venv/bin/activate`, or in Windows PowerShell with `.\.venv\Scripts\Activate.ps1`. Then install the dependencies and download the tokenizer.

```bash
python -m pip install -r requirements.txt
python -m tokenizer.download
```

### 2. Download the checkpoint

The 500M base model weights are hosted on Hugging Face. Download the file and save it as `checkpoints/sgpt-500m-base.weights.pt` inside this repo. Create the `checkpoints/` directory if needed. If you keep the file elsewhere, pass its path to `--checkpoint`. [Download the weights (491 MB)](https://huggingface.co/sahilbasera/SahilGPT-122M-Base/resolve/main/sgpt-500m-base.weights.pt?download=true)

### 3. Generate text and run the eval

```bash
python -m inference.generate --checkpoint checkpoints/sgpt-500m-base.weights.pt --prompt "The Earth orbits around the"
```

Run the same prompt suite used in the results above. Choose a new output filename each time you want to preserve a run.

```bash
python -m evaluation.evaluate_base --checkpoint checkpoints/sgpt-500m-base.weights.pt --suite v2 --output outputs/eval-500m.json
```

## Reproduce pretraining

The training commands below use Bash and a CUDA GPU with BF16 support. Use a CUDA-enabled PyTorch build for this workflow. The data preparation commands stream from Hugging Face and write about 1.59 GB of packed shards under `data/shards/`. Each rolling training checkpoint takes about 1.47 GB, plus space for temporary writes and milestone snapshots.

### 1. Prepare the first 100M tokens and the next 400M

```bash
python -m data.prepare_dataset --stream --train-tokens 100000000

python -m data.prepare_dataset --stream --train-tokens 400000000 \
  --continue-from data/shards/fineweb_edu_100000000_tokens/manifest.json \
  --output-dir data/shards/fineweb_edu_400m_continuation
```

The first command assigns about 1% of documents to validation by hashing their text. The continuation verifies the original sample, skips its documents, and excludes exact duplicates and held-out documents. The trainer uses the original validation shards in both stages.

### 2. Train the 100M checkpoint

```bash
python -m training.train --device cuda --model full --precision bf16 \
  --manifest data/shards/fineweb_edu_100000000_tokens/manifest.json \
  --checkpoint checkpoints/sgpt-100m-final.pt \
  --batch-size 1 --grad-accum-steps 16 --steps 3052 \
  --learning-rate 0.0003 --min-learning-rate 0.00003 --warmup-steps 150 \
  --schedule-steps 3052 --max-grad-norm 1.0 --save-every 250
```

### 3. Continue to 500M tokens

```bash
python -m training.train --device cuda --model full --precision bf16 \
  --manifest data/shards/fineweb_edu_400m_continuation/manifest.json \
  --validation-manifest data/shards/fineweb_edu_100000000_tokens/manifest.json \
  --init-from checkpoints/sgpt-100m-final.pt --checkpoint checkpoints/sgpt-500m-final.pt \
  --batch-size 1 --grad-accum-steps 16 --steps 12208 \
  --learning-rate 0.0002 --min-learning-rate 0.00002 --warmup-steps 200 \
  --schedule-steps 12208 --max-grad-norm 1.0 --save-every 500 \
  --milestone-steps 4578 12208
```

The continuation starts with the 100M model weights and a fresh optimizer. The milestone flags save model-only snapshots at ~250M and 500M total tokens. To resume an interrupted stage, rerun its command with `--resume` and the same checkpoint and training settings. For the continuation stage, replace the `--init-from` argument and its path with `--resume`.
