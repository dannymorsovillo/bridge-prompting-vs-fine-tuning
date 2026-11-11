"""Bounded GPU benchmark using frozen production setup and fresh subprocesses."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CASES = [('baseline', 1, False), ('update_checks', 1, True),
         ('batch2', 2, True), ('batch4', 4, True)]


def child(case, destination):
    # Frozen imports live next to this launcher. Only datasets/model revision
    # are read from the shared project; no production code is executed.
    os.chdir(PROJECT)
    os.environ['BRIDGE_TRAINING_SEED'] = '42'
    os.environ.pop('BRIDGE_RESUME_CHECKPOINT', None)
    notebook = json.loads((HERE / 'setup.ipynb').read_text())
    scope = {'__name__': '__benchmark__'}
    started = time.perf_counter()
    for index in [1, 3, 5, 7, 9]:
        exec(compile(''.join(notebook['cells'][index]['source']), f'setup:{index}', 'exec'), scope)
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback
    from optimizations import require_finite_gradients, candidate_scores_batched
    _, batch, boundary_only = next(row for row in CASES if row[0] == case)
    model = scope['model']
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - started

    class CheckedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            loss = result[0] if return_outputs else result
            if not torch.isfinite(loss).all().item():
                raise FloatingPointError(f'Nonfinite loss at step {self.state.global_step}')
            return result

        def training_step(self, model, inputs, *args, **kwargs):
            loss = super().training_step(model, inputs, *args, **kwargs)
            if not boundary_only or self.accelerator.sync_gradients:
                require_finite_gradients(model)
            return loss

    class Timer(TrainerCallback):
        def __init__(self):
            self.started = None
            self.seconds = None

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 5:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                self.started = time.perf_counter()
            if state.global_step == 30:
                torch.cuda.synchronize()
                self.seconds = time.perf_counter() - self.started
                control.should_training_stop = True
            return control

    config = dict(scope['TRAINING_CONFIG'])
    config.update(per_device_train_batch_size=batch, gradient_accumulation_steps=16 // batch,
                  eval_strategy='no', save_strategy='no', load_best_model_at_end=False,
                  logging_steps=5, disable_tqdm=True)
    # Keep the original three-epoch scheduler horizon; stop via callback so
    # changing max_steps does not compress the learning-rate schedule.
    timer = Timer()
    trainer = CheckedTrainer(model=model, args=TrainingArguments(output_dir=str(destination / case), **config),
                             train_dataset=scope['train_dataset'], data_collator=scope['collator'],
                             processing_class=scope['tokenizer'], callbacks=[timer])
    trainer.train()
    if timer.seconds is None:
        raise RuntimeError('Benchmark did not complete all measured updates')
    result = {'case': case, 'status': 'training_passed', 'microbatch': batch,
              'gradient_accumulation': 16 // batch, 'setup_seconds': setup_seconds,
              'warmup_updates': 5, 'measured_updates': 25,
              'seconds_per_update': timer.seconds / 25,
              'examples_per_second': 25 * 16 / timer.seconds,
              'training_peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
              'training_peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
              'training_config': config, 'lora': scope['LORA_CONFIG'],
              'versions': scope['versions'], 'data_provenance': scope['DATA_PROVENANCE']}
    (destination / f'{case}.json').write_text(json.dumps(result, indent=2))
    # Validate the same trained model, texts and scoring rule on both paths.
    # Includes short, median-length and longest prompts; not an accuracy study.
    validation = scope['validation']
    indices = sorted(range(len(validation)), key=lambda i: len(scope['validation_dataset'][i]['input_ids']))
    sample_indices = [indices[round(i * (len(indices)-1) / 11)] for i in range(12)]
    texts = validation.iloc[sample_indices]['text'].tolist()
    kwargs = dict(model=model, candidate_ids=scope['candidate_ids'], prompt_encoder=scope['encode_excerpt'],
                  max_input_tokens=scope['MAX_INPUT_TOKENS'], labels=scope['LABELS'])
    serial = scope['score_candidates']
    serial(texts[0], **kwargs)
    candidate_scores_batched(texts[0], **kwargs)
    torch.cuda.synchronize(); start = time.perf_counter()
    reference = [serial(text, **kwargs) for text in texts]
    torch.cuda.synchronize(); serial_seconds = time.perf_counter() - start
    start = time.perf_counter()
    batched = [candidate_scores_batched(text, **kwargs) for text in texts]
    torch.cuda.synchronize(); batched_seconds = time.perf_counter() - start
    expected = torch.tensor([[row['log_score_' + label] for label in scope['LABELS']] for row in reference])
    actual = torch.tensor(batched)
    # Explicit absolute tolerance; report exact difference rather than assuming
    # bitwise equality across BF16 batch shapes.
    difference = (actual - expected).abs().max().item()
    agree = actual.argmax(-1).eq(expected.argmax(-1)).all().item()
    result['validation'] = {'n': len(texts), 'sentence_ids': validation.iloc[sample_indices]['sentence_id'].tolist(),
                            'labels': scope['LABELS'], 'serial_log_scores': expected.tolist(),
                            'batched_log_scores': actual.tolist(),
                            'serial_predictions': [row['prediction'] for row in reference],
                            'batched_predictions': [scope['LABELS'][i] for i in actual.argmax(-1).tolist()],
                            'serial_seconds': serial_seconds, 'batched_seconds': batched_seconds,
                            'max_absolute_log_score_difference': difference, 'tolerance': 0.05,
                            'all_predictions_agree': agree,
                            'passed': bool(agree and difference <= 0.05)}
    torch.cuda.synchronize(); start = time.perf_counter()
    trainer._save_checkpoint(model, trial=None)
    torch.cuda.synchronize()
    result['checkpoint_save_seconds'] = time.perf_counter() - start
    result['status'] = 'passed' if result['validation']['passed'] else 'scoring_mismatch'
    (destination / f'{case}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--case', choices=[row[0] for row in CASES])
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    if args.check:
        for path in [HERE / 'run.py', HERE / 'optimizations.py', *sorted((HERE / 'scripts').glob('*.py'))]:
            ast.parse(path.read_text())
        for cell in json.loads((HERE / 'setup.ipynb').read_text())['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
        print('Isolated benchmark syntax passed; no GPU code executed.')
        return
    if args.case:
        child(args.case, args.destination)
        return
    from datetime import datetime, timezone
    root = Path(os.environ.get('BRIDGE_STORAGE_ROOT', str(PROJECT)))
    destination = root / 'benchmarks/speed_v1' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination.mkdir(parents=True)
    summary = {'job_id': os.environ.get('SLURM_JOB_ID'), 'directory': str(destination), 'cases': []}
    started = time.monotonic()
    for case, _, _ in CASES:
        remaining = 1650 - (time.monotonic() - started)
        if remaining < 60:
            summary['cases'].append({'case': case, 'status': 'skipped_time_budget'})
            continue
        print(f'Starting {case}; outputs: {destination}', flush=True)
        with (destination / f'{case}.log').open('w') as log:
            try:
                done = subprocess.run([sys.executable, '-u', str(HERE / 'run.py'), '--case', case,
                                       '--destination', str(destination)], stdout=log, stderr=subprocess.STDOUT,
                                      timeout=min(450, remaining))
                status = 'process_completed' if done.returncode == 0 else 'failed'
            except subprocess.TimeoutExpired:
                status = 'timeout'
        summary['cases'].append({'case': case, 'status': status})
        (destination / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
