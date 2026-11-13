# First epoch microbatch 4 stability run

Fresh seed-42 weights; learning rate 1e-4, microbatch 4, accumulation 4, rank 8,
alpha 32, dropout 0.05. All data, labels, and splits are unchanged. Frozen local
helpers keep this separate from production jobs and the speed benchmark.

The Trainer retains its three-epoch scheduler horizon, but an epoch-end callback
stops training after the first epoch, including scheduled evaluation and saving.
This reaches about 928 optimizer updates, past the roughly 84-update LR warm-up.
It then repeats serial validation on the saved best adapter. Loss is checked on
every microbatch; gradients are checked only before optimizer updates. Batched
candidate scoring is deliberately excluded because it failed score agreement.

Request: one GPU and 90 minutes. The short benchmark suggests about 28 minutes
of epoch-1 training plus two serial validations and setup; this is an estimate,
not a guarantee. A time limit is not evidence of a numerical failure.

Run from the project directory on DeltaAI:

```bash
mkdir -p logs
sbatch benchmarks/stability_v1/stability.sbatch
```

Logs: `logs/stability-JOBID.out` and `.err`. Results use the usual metrics,
predictions, per-class, confusion-matrix, subgroup and run-config formats under
`$BRIDGE_STORAGE_ROOT/results/bridge_stability/RUN_ID/`. Checkpoints are under
`$BRIDGE_STORAGE_ROOT/checkpoints/bridge_stability/RUN_ID/`. The config explicitly
records the diagnostic condition, stop epoch, completed epoch/updates, and
three-epoch scheduler horizon. A complete status means this diagnostic completed,
not that three epochs were trained.

Success requires finite training loss/gradients through epoch 1, completed serial
validation, and the expected saved metrics. It establishes first-epoch stability
only. Follow with a full run before claiming three-epoch stability or accuracy.

Keep learning rate at 1e-4 for this experiment. The 2e-4 result has only one seed;
the 1e-4 mean across seeds does not establish which LR is better. After the faster
configuration is stable, compare 1e-4 and 2e-4 with matched seeds and the same
microbatch, checks and evaluator. Changing LR now would confound that diagnosis.
