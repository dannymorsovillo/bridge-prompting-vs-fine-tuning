# Microbatch-4 nonfinite-gradient diagnostic

The stability_v1 microbatch-4 run stopped with `Nonfinite gradients before optimizer step 41`.
The loss was finite on every microbatch, so the NaN/Inf values appeared during backprop.
Every microbatch-1 run has been stable; both microbatch-4 runs failed early.
This job finds out why. It does not train a usable model.

## What it does
1. Runs stability_v1 setup cells 1, 3, 5, 7 and 9 verbatim, using the frozen
   `stability_v1/scripts` helpers. That gives the same seed-42 adapter initialization,
   data order, learning rate 1e-4, microbatch 4 × accumulation 4 and three-epoch scheduler
   horizon as the failed stability_v1 run. Evaluation and checkpoint saving are turned off; they don't
   affect training before epoch end.
2. Trains while checking gradients after **every** microbatch. It records each
   microbatch's inputs and CPU/CUDA RNG state. It never applies an update with bad gradients.
3. At the first nonfinite update, it saves `bad_update.pt` (inputs and RNG states) and
   `adapter_before_update/` so the update can be replayed offline later. Then it replays the update:
   - each microbatch alone, with its original RNG state, to find the culprit microbatch
   - the culprit again, to check whether the failure is deterministic
   - the culprit with per-layer forward/gradient probes, to find the origin layer
   - the culprit in eval mode (no LoRA dropout)
   - the culprit with SDPA forced to the math, mem-efficient and cuDNN backends, and with eager attention
   - each culprit example alone with no padding, in train and eval mode
4. Writes `report.json` and `report.md`, including a plain-language conclusion.

If no nonfinite update occurs within 80 updates (`--max-updates N` or
`BRIDGE_DIAG_MAX_UPDATES`), the report says `not_reproduced`. That result means the
failure is nondeterministic, which is useful to know too.

## Reading the result
| Finding | Likely cause | Fix to test next (one change, matched seed) |
|---|---|---|
| Finite with math/eager, nonfinite with default SDPA | attention kernel bug | force that backend or `attn_implementation="eager"` |
| Culprit examples finite alone, batch fails under every kernel | padding/masking | length-grouped batches, or microbatch 2 |
| One example fails alone with no padding | that example | inspect the example; it would fail at microbatch 1 too |
| Only the accumulated update fails | gradient overflow | look at gradient scale; not a batching issue |
| Not reproduced / repeat finite | nondeterminism | rerun once; consider deterministic kernels |

## Run
Upload from the Mac, then submit from `~/IT299` on DeltaAI:

```bash
rsync -av benchmarks/nonfinite_diag_v1/ deltaai-login:~/IT299/benchmarks/nonfinite_diag_v1/
```

```bash
cd ~/IT299 && mkdir -p logs && sbatch benchmarks/nonfinite_diag_v1/diag.sbatch
```

The time limit is 30 minutes. Expect about 2 minutes of setup, about 1.5 minutes to reach
update 41, then a few minutes of replays. Logs: `logs/nonfinite-diag-JOBID.out` / `.err`.
Report: `$BRIDGE_STORAGE_ROOT/results/bridge_nonfinite_diag/RUN_ID/report.md` (the path is
printed at the end of the `.out` log).

Local checks (no GPU):

```bash
python3 benchmarks/nonfinite_diag_v1/run.py --check
python3 -m unittest discover -s benchmarks/nonfinite_diag_v1 -p 'test_*.py'
```
