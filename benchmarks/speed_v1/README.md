# Isolated speed benchmark

This directory freezes the notebook setup and helper modules. Production seed
jobs do not import it. Shared train/validation CSVs and the pinned model revision
are read without modification; the test set is never loaded.

Submit from `~/IT299` with:

```bash
mkdir -p logs
sbatch benchmarks/speed_v1/benchmark.sbatch
```

The requested limit is 30 minutes. Four independent processes test microbatch 1
with per-microbatch gradient checks, then microbatches 1, 2, and 4 with checks at
accumulation boundaries before clipping/optimizer updates. Loss checks remain
on every microbatch. Effective batch size stays 16; learning rate is 1e-4,
rank/alpha 8/32, dropout 0.05, and seed 42. Each process loads fresh base weights
and adapters, uses the original three-epoch scheduler horizon, and stops after
five warm-up plus 25 measured optimizer updates. Identical dataset shuffle seed
is used; batch-dependent floating-point effects and dropout prevent claims of
identical optimization trajectories.

Each case has a 450-second limit; the suite has a 1,650-second soft budget. A case
can fail or time out without preventing later cases. Inspect summary.json and
individual logs/results: Slurm COMPLETED alone does not mean every case passed.

After training, 12 validation examples spanning prompt lengths are scored both
serially and with their three candidates batched together. This version does
not batch different excerpts and avoids cross-example padding in evaluation.
All predictions must agree and maximum absolute log-score difference must be
at most 0.05. This limited BF16 check is a gate, not proof of full-set equivalence;
verify the full validation set before adopting the evaluator for research runs.
Prediction writes are buffered into the final per-case JSON rather than written
one example at a time. One full recovery checkpoint save is also timed.

Outputs and checkpoints stay under `$BRIDGE_STORAGE_ROOT/benchmarks/speed_v1/`;
the path is printed in `logs/speed-JOBID.out`. No production artifacts are replaced.
Use training seconds/update and measured validation time separately when estimating
full runtime; these short, length-spanning samples are not definitive runtime or
accuracy estimates. Do not reduce a full-job wall-time limit solely from this test.

Local checks:

```bash
python3 benchmarks/speed_v1/run.py --check
python3 -m unittest discover -s benchmarks/speed_v1 -p 'test_*.py'
bash -n benchmarks/speed_v1/benchmark.sbatch
```
