# Qwen2.5-7B-Instruct validation comparison

Evaluate the untrained `Qwen/Qwen2.5-7B-Instruct` with the revised BRIDGE
definition, using the existing dataset only. No adapters or training are involved.
The default pilot scores 36 fixed validation examples (12 per class) under
zero-shot and all six three-shot demonstration orders. Pilot accuracy is not a
full validation result.

The demonstration IDs and orders match the 3B revised few-shot seed-45 run
`20261022T225813702433Z`. Each demonstration comes from training. The full run
evaluates all 1,857 validation examples; neither mode reads the test split.
Dataset checksums are verified against the existing manifest.

Frozen copies of the production scoring helpers preserve serial candidate-label
scoring: summed conditional log probabilities including EOS, with no length
normalization. Precision is NF4 with double quantization and BF16 compute;
attention uses SDPA. Prompts are not truncated. The pilot pins the Hugging Face
model revision in the results root, and full evaluation reuses that revision.

## Run on DeltaAI

Upload `experiments/large_7b/` from the Mac to `~/IT299/experiments/large_7b/`.
The existing `data/processed/` files must also be present on DeltaAI.
From `~/IT299`, submit the pilot:

```bash
mkdir -p logs
sbatch experiments/large_7b/evaluate.sbatch
```

The default allocation is 30 minutes, including initial model download/loading.
It is a requested limit, not a measured runtime. Inspect the pilot's latency,
throughput and peak memory before selecting a full-run walltime. Full evaluation
uses the same job with `--full`; set Slurm's time option before the script path:

```bash
sbatch --time=HH:MM:SS experiments/large_7b/evaluate.sbatch --full
```

Replace `HH:MM:SS` with a limit based on measured pilot throughput plus loading
and output overhead. `--condition zero` or `--condition few` selects a subset.

Outputs go to `$BRIDGE_STORAGE_ROOT/results/bridge_large_7b/<timestamp>/`.
Each condition writes the familiar `predictions.csv`, `metrics.json`,
`per_class.csv`, `confusion_matrix.csv`, `subgroups.csv`, `run_config.json`, and
`validation_sample_ids.csv`. `comparison.csv` contains condition-level metrics.
Compare full zero-shot to 3B revised zero-shot; average the six full few-shot
orders when comparing to the corresponding 3B six-order mean. Compare both to
the existing 3B QLoRA results separately, since prompting and tuning differ.

Local setup check (does not load the model):

```bash
.venv/bin/python experiments/large_7b/evaluate_7b.py --check
```
