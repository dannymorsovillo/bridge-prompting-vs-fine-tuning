"""Reproduce the microbatch-4 nonfinite-gradient failure and replay the bad update."""
import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STABILITY = PROJECT / 'benchmarks/stability_v1'
NOTEBOOK = STABILITY / 'experiment.ipynb'
# Setup cells reused verbatim from stability_v1 so model init, data and RNG match job 3577016.
SETUP_CELLS = {1: 'disable_transformer_engine', 3: 'TRAINING_CONFIG', 5: 'load_verified_split',
               7: 'AnswerOnlyCollator', 9: 'get_peft_model'}


def setup_sources():
    cells = json.loads(NOTEBOOK.read_text())['cells']
    sources = {}
    for index, marker in SETUP_CELLS.items():
        cell = cells[index]
        source = ''.join(cell['source'])
        assert cell['cell_type'] == 'code' and marker in source, f'stability_v1 cell {index} changed.'
        sources[index] = source
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--max-updates', type=int,
                        default=int(os.environ.get('BRIDGE_DIAG_MAX_UPDATES', '80')))
    args = parser.parse_args()
    sources = setup_sources()
    if args.check:
        for source in sources.values():
            ast.parse(source)
        for name in ('diagnostics.py', 'report.py', 'run.py'):
            ast.parse((HERE / name).read_text())
        print('Diagnostic setup cells and modules validated. No training executed.')
        return

    os.chdir(PROJECT)
    sys.path.insert(0, str(STABILITY))  # frozen stability_v1 helpers, as in job 3577016
    sys.path.insert(1, str(HERE))
    os.environ['BRIDGE_TRAINING_SEED'] = '42'
    os.environ['BRIDGE_RUN_ID'] = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    os.environ.pop('BRIDGE_RESUME_CHECKPOINT', None)
    print('Run ID:', os.environ['BRIDGE_RUN_ID'], flush=True)
    print(f'Seed 42, microbatch 4, accumulation 4; stop after {args.max_updates} updates.', flush=True)

    scope = {'__name__': '__main__'}
    for index, source in sources.items():
        print(f'Executing stability_v1 cell {index}', flush=True)
        exec(compile(source, f'stability_v1/experiment.ipynb:cell-{index}', 'exec'), scope)
        if index == 3:
            scope['CHECKPOINT_DIR'] = scope['STORAGE_ROOT'] / 'checkpoints/bridge_nonfinite_diag' / scope['RUN_ID']
            scope['RESULTS_DIR'] = scope['STORAGE_ROOT'] / 'results/bridge_nonfinite_diag' / scope['RUN_ID']

    from transformers import TrainingArguments
    from diagnostics import DiagnosticComplete, DiagnosticTrainer, StopAfterUpdates, environment
    from report import write_report

    # Same optimizer, scheduler horizon, seeds and precision; no evaluation or saving.
    config = {**scope['TRAINING_CONFIG'], 'eval_strategy': 'no', 'save_strategy': 'no',
              'load_best_model_at_end': False}
    lookup = defaultdict(list)
    for row, ids in enumerate(scope['train_dataset']['input_ids']):
        lookup[tuple(ids)].append(row)
    results_dir = scope['RESULTS_DIR']
    results_dir.mkdir(parents=True, exist_ok=False)
    report_base = {'run_id': scope['RUN_ID'], 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                   'reproduces_job': '3577016', 'max_updates': args.max_updates,
                   'training_config': scope['TRAINING_CONFIG'], 'lora': scope['LORA_CONFIG'],
                   'model': scope['lock'], 'versions': scope['versions']}
    trainer = DiagnosticTrainer(
        model=scope['model'], args=TrainingArguments(output_dir=str(scope['CHECKPOINT_DIR']), **config),
        train_dataset=scope['train_dataset'], data_collator=scope['collator'],
        processing_class=scope['tokenizer'], callbacks=[StopAfterUpdates(args.max_updates)],
        diag_dir=results_dir, train_frame=scope['train'], row_lookup=lookup, report_base=report_base,
    )
    print('Diagnostic outputs:', results_dir, flush=True)
    scope['model'].train()
    try:
        trainer.train()
        report = {**report_base, 'status': 'not_reproduced', 'environment': environment(),
                  'completed_updates': trainer.state.global_step}
        from report import conclude
        report['conclusion'] = conclude(report)
        write_report(report, results_dir)
    except DiagnosticComplete as done:
        print(done, flush=True)
        report = trainer.report
    print('\n'.join(['Conclusion:'] + [f'- {line}' for line in report['conclusion']]), flush=True)
    print('Report:', results_dir / 'report.md', flush=True)


if __name__ == '__main__':
    main()
