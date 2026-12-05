# Comparing Prompting and Fine-Tuning for Bias Classification

Project investigating whether a smaller language model, fine-tuned using parameter-efficient methods, can achieve classification performance comparable to a larger model using prompting alone.

> **Content warning:** The BRIDGE dataset contains potentially harmful and derogatory language, including slurs, stereotypes, and discriminatory text about social groups, some of it quoted from historical laws and social media posts. This text appears in the files under `data/`, in the prediction files under `results/`, and in some reports. It is included only for research on detecting bias and does not reflect the views of the author.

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

## Architecture

```mermaid
flowchart LR
subgraph S1["1. Data preparation (local machine)"]
RAW[("BRIDGE dataset, pinned revision")]
PREP["prepare_bridge.py: clean, remove duplicates, group near-copies"]
TR[("Train: 14,846")]
VA[("Validation: 1,857")]
TE[("Test: 1,857, used once")]
end
subgraph S2["2. Training and selection (DeltaAI GPU)"]
SELECT["Choose prompt, alpha and batch setting on validation"]
TRAIN["QLoRA training: Qwen2.5-3B, 4-bit, rank 8, alpha 32"]
ADAPT[("3 adapters: seeds 42, 43, 44")]
end
subgraph S3["3. Final test (DeltaAI GPU)"]
HUB["evaluate_test.py: score every approach on the test set"]
Z3["3B zero-shot"]
F3["3B few-shot, 3 training examples"]
Q3["3B QLoRA, 3 seeds"]
Z7["7B zero-shot"]
F7["7B few-shot, 3 training examples"]
PRED[("Test predictions and metrics")]
end
subgraph S4["4. Analysis (local machine)"]
ANALYZE["analyze_test.py: compare approaches with 95% ranges"]
REPORT[/"Findings report"/]
end
RAW --> PREP
PREP --> TR
PREP --> VA
PREP --> TE
TR --> TRAIN
VA --> SELECT
SELECT --> TRAIN
TRAIN --> ADAPT
ADAPT --> HUB
TE --> HUB
HUB --> Z3
HUB --> F3
HUB --> Q3
HUB --> Z7
HUB --> F7
Z3 --> PRED
F3 --> PRED
Q3 --> PRED
Z7 --> PRED
F7 --> PRED
PRED --> ANALYZE
ANALYZE --> REPORT
style S1 fill:none,stroke:none
style S2 fill:none,stroke:none
style S3 fill:none,stroke:none
style S4 fill:none,stroke:none
```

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

**Requirements:** a Slurm cluster with one BF16-capable CUDA GPU (we used an NVIDIA GH200 on NCSA DeltaAI with torch 2.11.0, transformers 4.57.3, peft 0.19.1, bitsandbytes 0.49.2), and Python 3 locally. Models download from Hugging Face at the revisions pinned in `results/*/model_revision.json`.

1. **Set up and check the data.** The pinned dataset and the 80/10/10 splits are in `data/`. Rebuilding them gives identical output.
   ```bash
   git clone https://github.com/dannymorsovillo/bridge-prompting-vs-fine-tuning.git && cd bridge-prompting-vs-fine-tuning
   python3 -m venv .venv && .venv/bin/pip install numpy pandas torch ipython
   .venv/bin/python scripts/prepare_bridge.py && .venv/bin/python -m unittest discover -s tests
   ```
2. **Adapt the job scripts.** Change the Slurm account, partition and storage path in `jobs/train_qlora.sbatch` and `experiments/final_test/evaluate.sbatch`, then copy the repository to the cluster.
3. **Train QLoRA with three seeds** (about 2 hours each):
   ```bash
   mkdir -p logs
   for seed in 42 43 44; do sbatch jobs/train_qlora.sbatch --seed $seed; done
   ```
   The reported models used microbatch 1 × 16 accumulation steps. The notebook now uses 4 × 4, which gave the same validation score 2.7 times faster. Keep cuDNN attention disabled, as the notebook does, to avoid NaN gradients.
4. **Score the test set once.** Add your three run IDs to `experiments/final_test/conditions.json`, then:
   ```bash
   sbatch experiments/final_test/evaluate.sbatch --model small
   sbatch --time=02:00:00 experiments/final_test/evaluate.sbatch --model large
   ```
5. **Analyze.** Copy `results/bridge_test_final/` back and run `.venv/bin/python -I experiments/final_test/analyze_test.py`. Expect results close to the table above; new seeds move QLoRA slightly (ours ranged 0.847 to 0.855).

Full details are in `jobs/README.md`, `experiments/final_test/README.md` and `RESEARCH_DESIGN.md`.

## Project Scope

The repository contains notebooks (in `src/`) and supporting code for dataset inspection, cleaning, model evaluation, and experiment analysis. GPU experiments run on NCSA DeltaAI.

Results measure agreement with BRIDGE's labels. They do not establish a general measure of fairness, and differences in source material and annotation practices are considered when interpreting model performance. Licensing and credit for the data and models are listed under [Data and model attribution](#data-and-model-attribution).

## Data and model attribution

**Dataset.** This project uses BRIDGE (Bias Register-Integrated Dataset for Generalized Evaluation), pinned to revision [`645e94f`](https://huggingface.co/datasets/bridge-benchmark-2026/BRIDGE/tree/645e94fc01424e36b1c7e8f7fe36a9089df96f7f). The BRIDGE paper is under anonymous review, so its authors have withheld the citation; it will be added here once it is published. Please cite BRIDGE, not this repository, as the source of the data.

BRIDGE combines text from seven public sources. Each source's text stays under its original license:

| Source | License |
|---|---|
| Pile of Law | CC BY-SA 4.0 |
| Social Bias Frames | CC BY 4.0 |
| On the Books: Jim Crow Laws | CC BY-NC-SA 4.0 |
| Mapping Inequality: Redlining Data | CC BY-NC-SA 4.0 |
| GovReport Summarization | CC0 |
| Comparative Agendas Project (CAP) | CC BY-NC-SA 4.0 |
| LSC Eviction Laws Database | CC0 |

BRIDGE's own labels and annotations are licensed CC BY-NC-SA 4.0. Of its 19,420 examples, 1,405 (7.2%) are generated antibias examples rather than real source text, marked `is_augmented = yes`.

**Data in this repository.** The files under `data/` and the prediction files under `results/` contain BRIDGE text and labels. They are shared under the same terms: non-commercial use only, with attribution, and any adapted version must use the same license. Text from each source also remains under that source's license above.

**Models.** [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) is released under the Qwen Research License, which allows non-commercial use only. This also applies to the QLoRA adapters trained from it. [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) is released under Apache 2.0. Both models are developed by the Qwen team at Alibaba Cloud.

**Code.** The code in this repository is released under the [MIT License](LICENSE). The license does not cover the data, predictions or model weights; their licenses are listed above.
