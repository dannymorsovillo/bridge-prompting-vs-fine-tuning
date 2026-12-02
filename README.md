# Comparing Prompting and Fine-Tuning for Bias Classification

Project investigating whether a smaller language model, fine-tuned using parameter-efficient methods, can achieve classification performance comparable to a larger model using prompting alone.

## Dataset

The project uses [BRIDGE](https://huggingface.co/datasets/bridge-benchmark-2026/BRIDGE), a dataset of English excerpts from legal, government, policy, and social-media sources. Each excerpt is assigned one of three labels:

- **Harmful:** biased, discriminatory, or demeaning framing.
- **Harmless:** neutral language without harmful bias or explicit opposition to bias.
- **Antibias:** explicit opposition to bias or discrimination.

This is a **stance** task, not sentiment analysis. The label depends on the position a text takes toward bias, not on its tone. A Jim Crow statute written in calm legal language is harmful; an angry post condemning discrimination is antibias. A model that relies on surface tone will get both wrong, so the task tests whether models can read stance and context.

Models receive the excerpt text without source or other dataset metadata. Fixed training, validation, and test splits support consistent comparisons, with duplicate handling intended to reduce overlap between splits.

## Research Approach

The study compares zero-shot prompting, few-shot prompting, and QLoRA fine-tuning of a smaller model. It also compares the fine-tuned smaller model with a larger prompted model.

The main research questions are:

1. For classifying the stance of text toward social bias (harmful, harmless, or antibias), does QLoRA fine-tuning improve a small model's performance over prompting alone?
2. Can a fine-tuned small model (3B) match or beat a larger prompted model (7B) on a task where the label depends on stance rather than tone?
3. Does the benefit of fine-tuning differ by kind of text (legal and government vs. social media) and by label, especially antibias? *(Secondary and descriptive: source and label are linked in BRIDGE, so these breakdowns describe where gains occur rather than test a separate hypothesis.)*
4. How do the approaches compare in training time, inference speed, and memory use?

Evaluation emphasizes macro-F1 and accuracy, alongside per-class performance and computational efficiency. Training and validation data support development, while the test set is reserved for final evaluation.

## Results

Final held-out test evaluation (1,857 excerpts, scored once on 2026-11-30):

| Condition | Test macro-F1 |
|---|---:|
| Qwen2.5-3B zero-shot | 0.586 |
| Qwen2.5-3B few-shot | 0.602 |
| **Qwen2.5-3B QLoRA (3-seed mean)** | **0.851** |
| Qwen2.5-7B zero-shot | 0.649 |
| Qwen2.5-7B few-shot | 0.610 |

QLoRA fine-tuning improves the 3B model by about 0.25 macro-F1 over prompting
and outperforms the prompted 7B model by at least 0.20; every pre-registered
comparison favors QLoRA with 95% intervals well clear of zero. Details,
uncertainty, subgroup results and limitations are in
[reports/final_test_findings.md](reports/final_test_findings.md).

## Replicating the results

These steps reproduce the final test results from a fresh clone. Training and evaluation ran on NCSA DeltaAI (one NVIDIA GH200 GPU per job); any Slurm cluster with a CUDA GPU that supports BF16 should work with small edits.

### What you need

- **Local machine:** Git and Python 3 with `numpy` and `pandas` for data preparation and the final analysis, plus `torch` and `ipython` to run the unit tests (a CPU-only install of torch is enough).
- **GPU cluster:** a Slurm account and a CUDA GPU with BF16. QLoRA training at microbatch 4 peaked at about 82 GiB of reserved GPU memory; microbatch 1 needs about 22 GiB. Evaluation needs under 8 GiB.
- **Software on the cluster:** the runs used the DeltaAI module `python/miniforge3_pytorch/2.11.0` with torch 2.11.0+cu130, transformers 4.57.3, peft 0.19.1, accelerate 1.14.0 and bitsandbytes 0.49.2.
- **Models:** downloaded automatically from Hugging Face at pinned revisions: Qwen2.5-3B-Instruct `aa8e725` and Qwen2.5-7B-Instruct `a09a354` (full hashes in `results/bridge_baseline/model_revision.json` and `results/bridge_large_7b/model_revision.json`).

### 1. Get the code and data

```bash
git clone https://github.com/dannymorsovillo/bridge-prompting-vs-fine-tuning.git
cd bridge-prompting-vs-fine-tuning
python3 -m venv .venv && .venv/bin/pip install numpy pandas torch ipython
```

The pinned BRIDGE CSV (revision `645e94f`) and the processed splits are in `data/`. To rebuild the splits yourself (the script verifies the raw file's checksum and produces identical output) and run the checks:

```bash
.venv/bin/python scripts/prepare_bridge.py
.venv/bin/python -m unittest discover -s tests -v
```

This gives 14,846 training, 1,857 validation and 1,857 test excerpts, split 80/10/10 with seed 42, keeping near-duplicate groups together.

### 2. Point the job scripts at your cluster

Edit the Slurm account (`bihk-dtai-gh`), partition (`ghx4`) and storage path (`/work/nvme/bihk/...`) in `jobs/train_qlora.sbatch` and `experiments/final_test/evaluate.sbatch`. Then copy the repository to the cluster (the commands in `jobs/README.md` use `rsync` to an SSH host named `deltaai-login`).

### 3. Train the QLoRA models (three seeds)

From the repository folder on the cluster:

```bash
mkdir -p logs
sbatch --job-name=bridge-s42 jobs/train_qlora.sbatch --seed 42
sbatch --job-name=bridge-s43 jobs/train_qlora.sbatch --seed 43
sbatch --job-name=bridge-s44 jobs/train_qlora.sbatch --seed 44
```

Each job runs `bridge_qlora_deltaai.ipynb` without Jupyter: rank 8, alpha 32, dropout 0.05, learning rate 1e-4, three epochs, effective batch size 16, validation after each epoch, keeping the best checkpoint by macro-F1. Each run takes about 2 hours and saves its best adapter to `checkpoints/bridge_qlora/<run_id>/best_adapter`.

Two notes:

- **Batch setting:** the reported adapters were trained at microbatch 1 with 16 accumulation steps (about 5 hours each). The notebook now uses microbatch 4 with 4 steps, the same effective batch, which matched microbatch 1 on validation (0.8487 vs 0.8490 macro-F1 at alpha 16) and is about 2.7 times faster. For an exact match, set `per_device_train_batch_size` to 1 and `gradient_accumulation_steps` to 16 in the notebook.
- **cuDNN attention is disabled.** With padded batches it produced NaN gradients on this software stack (see `benchmarks/nonfinite_diag_v1/`). Keep it disabled if you train with microbatch above 1.

### 4. Evaluate all five approaches on the test set

Put your three training runs in `experiments/final_test/conditions.json` (`run_id`, `slurm_job_id` and `seed` for each). The script checks each run's saved settings before using it. Then check the setup and submit both jobs:

```bash
python experiments/final_test/evaluate_test.py --model small --check
python experiments/final_test/evaluate_test.py --model large --check
sbatch --job-name=bridge-test-3b experiments/final_test/evaluate.sbatch --model small
sbatch --job-name=bridge-test-7b --time=02:00:00 experiments/final_test/evaluate.sbatch --model large
```

The 3B job (zero-shot, six few-shot orders, three QLoRA seeds) takes about 1.5 hours; the 7B job (zero-shot, six few-shot orders) about 45 minutes. All approaches use the same prompt, the same three training examples for few-shot (`experiments/large_7b/demonstrations.json`), 4-bit NF4 loading with BF16 compute, and candidate-label scoring. Score the test set only once. The script refuses to score it again unless you pass `--allow-rerun`. To confirm your adapters work before touching test, add `--conditions qlora --split validation`.

### 5. Analyze the results

Copy `results/bridge_test_final/` back to your local machine and run:

```bash
.venv/bin/python -I experiments/final_test/analyze_test.py
```

This runs the paired bootstrap (10,000 resamples of near-duplicate groups, 95% intervals) with the 0.02 macro-F1 margin and writes tables to `results/bridge_test_final/analysis/`. Expect results close to the table above. Retraining with new seeds changes the QLoRA scores slightly (our three seeds spanned 0.847 to 0.855 on test).

More detail: `jobs/README.md` (training), `experiments/final_test/README.md` (test evaluation) and `RESEARCH_DESIGN.md` (data preparation and study design).

## Project Scope

The repository contains notebooks and supporting code for dataset inspection, cleaning, model evaluation, and experiment analysis. GPU experiments run on NCSA DeltaAI.

Results measure agreement with BRIDGE's labels. They do not establish a general measure of fairness, and differences in source material and annotation practices are considered when interpreting model performance. Dataset source attribution and applicable licenses are preserved.
