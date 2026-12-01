# Final held-out test evaluation

Scores the BRIDGE test split (1,857 rows) once, using the conditions frozen in
`conditions.json`. Nothing here trains, tunes or selects; every choice was made
on training and validation data.

| Job | Model | Conditions |
|---|---|---|
| `--model small` | Qwen2.5-3B-Instruct | zero-shot, few-shot (6 orders), QLoRA alpha 32 seeds 42/43/44 |
| `--model large` | Qwen2.5-7B-Instruct | zero-shot, few-shot (6 orders) |

All conditions use the revised prompt (`revised_antibias_v1`), the pinned model
revisions, the seed-45 demonstrations in `experiments/large_7b/demonstrations.json`,
candidate-label scoring (summed log probabilities including EOS, no length
normalization), NF4 + double quantization with BF16 compute, SDPA attention with
cuDNN SDPA disabled, batch size 1 and no truncation.

**QLoRA selection.** Alpha 32 was chosen over alpha 16 on the three-seed
validation mean (0.8511 vs 0.8447 macro-F1; alpha 32 higher at every seed). The
alpha-32 adapters are the existing microbatch-1 runs (jobs 3525061, 3528122,
3528123). Each seed's best validation adapter is evaluated and the result is
reported as mean ± SD across seeds, not as a single chosen seed. The script
refuses an adapter whose `run_config.json` is not complete, alpha 32, rank 8,
the expected job/seed, the revised prompt and the pinned model revision.

## Results (completed 2026-11-30)

Scored once by jobs 3698742 (3B, `small_20261130T040410432798Z`) and 3698744
(7B, `large_20261130T040409959080Z`). All 17 condition runs are complete on
1,857 test rows; no reruns. Full write-up: `reports/final_test_findings.md`.

| Condition | Test macro-F1 | 95% CI |
|---|---:|---|
| 3B zero-shot | 0.586 | 0.564–0.609 |
| 3B few-shot (6-order mean) | 0.602 | 0.581–0.622 |
| 3B QLoRA α32 (3-seed mean) | 0.851 | 0.835–0.866 |
| 7B zero-shot | 0.649 | 0.626–0.671 |
| 7B few-shot (6-order mean) | 0.610 | 0.590–0.630 |

All four primary comparisons are **better** for 3B QLoRA (differences +0.20 to
+0.26, all intervals far outside the 0.02 margin). Rerun the analysis locally:

```bash
.venv/bin/python -I experiments/final_test/analyze_test.py
```

Outputs go to `results/bridge_test_final/analysis/`. The generated-only view
contains only antibias rows, so its macro-F1 is capped at 1/3; use accuracy
there.

## Before submitting

The research design asks for these to be fixed before the test set is scored.
Record them here and commit before submitting:

- **"Comparable" margin:** 0.02 macro-F1 (absolute), fixed 2026-11-29 before
  any test scoring. Two conditions are called comparable only if the entire 95%
  paired bootstrap interval for their macro-F1 difference lies within
  [-0.02, +0.02]. If the interval excludes 0 and is not entirely inside the
  margin, the higher condition is reported as better; otherwise the result is
  inconclusive. Rationale: about three times the alpha-32 seed-to-seed SD on
  validation (0.0066) and wider than the full seed range (0.847–0.859), so
  differences inside it are on the scale of retraining noise.
- **Uncertainty analysis:** paired bootstrap of macro-F1 differences on the test
  predictions, resampling `group_id` duplicate groups (not single rows), 10,000
  resamples, 95% percentile intervals. Primary comparisons: QLoRA 3B (seed mean)
  vs 3B zero-shot, vs 3B few-shot (six-order mean), and vs 7B zero-shot and 7B
  few-shot (six-order mean). A nonsignificant difference is not evidence of
  equivalence.

## Upload from your Mac

```bash
cd /Users/danny/Desktop/IT299
rsync -av experiments/final_test experiments/large_7b deltaai-login:~/IT299/experiments/
rsync -av scripts/ deltaai-login:~/IT299/scripts/
rsync -av results/bridge_baseline/model_revision.json deltaai-login:~/IT299/results/bridge_baseline/
rsync -av results/bridge_large_7b/model_revision.json deltaai-login:~/IT299/results/bridge_large_7b/
```

`data/processed/` must already be on DeltaAI; the script verifies checksums.

## Check on DeltaAI (no model loaded)

```bash
cd ~/IT299
module load python/miniforge3_pytorch/2.11.0
conda activate base
python experiments/final_test/evaluate_test.py --model small --check
python experiments/final_test/evaluate_test.py --model large --check
ls /work/nvme/bihk/dmorsovillo/IT299/checkpoints/bridge_qlora/{20261104T034346161259Z,20261106T101158535968Z,20261106T101401106135Z}/best_adapter
```

## Optional pre-flight: reproduce validation

Rescores validation with the three alpha-32 adapters (about 40 minutes). Expect
macro-F1 close to 0.8587, 0.8476 and 0.8470. It does not read the test split.

```bash
sbatch --time=01:30:00 experiments/final_test/evaluate.sbatch --model small --conditions qlora --split validation
```

## Submit the test evaluation

```bash
mkdir -p logs
sbatch --job-name=bridge-test-3b experiments/final_test/evaluate.sbatch --model small
sbatch --job-name=bridge-test-7b --time=02:00:00 experiments/final_test/evaluate.sbatch --model large
```

Expected runtime from validation latency: about 1.5 hours for the 3B job and
about 45 minutes for the 7B job, plus model loading. The two jobs are independent
and can run at the same time. Logs are `logs/test-JOBID.out` and `.err`.

Each job writes `$BRIDGE_STORAGE_ROOT/results/bridge_test_final/<model>_<timestamp>/`
with one folder per condition (`predictions.csv`, `metrics.json`, `per_class.csv`,
`confusion_matrix.csv`, `subgroups.csv`, `run_config.json`, `test_sample_ids.csv`)
and a `comparison.csv`. A completed test job writes
`<model>_<conditions>_completed.json`; the script then refuses to score the same
conditions on test again unless `--allow-rerun` is passed, which is recorded in
each `run_config.json`.

## Pull results to your Mac

```bash
rsync -av deltaai-login:/work/nvme/bihk/dmorsovillo/IT299/results/bridge_test_final/ /Users/danny/Desktop/IT299/results/bridge_test_final/
rsync -av deltaai-login:~/IT299/logs/ /Users/danny/Desktop/IT299/logs/
```

## Local check

```bash
.venv/bin/python experiments/final_test/evaluate_test.py --model small --check
bash -n experiments/final_test/evaluate.sbatch
```
