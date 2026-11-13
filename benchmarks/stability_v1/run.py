"""Run the isolated first-epoch stability experiment with serial validation."""
import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = HERE / 'experiment.ipynb'
    notebook = json.loads(path.read_text())
    if args.check:
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
        print('Stability notebook syntax validated. No training executed.')
        return
    os.chdir(HERE.parents[1])
    os.environ['BRIDGE_TRAINING_SEED'] = '42'
    os.environ['BRIDGE_RUN_ID'] = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    os.environ.pop('BRIDGE_RESUME_CHECKPOINT', None)
    print('Run ID:', os.environ['BRIDGE_RUN_ID'], flush=True)
    print('Microbatch 4; accumulation 4; serial validation; stop after epoch 1.', flush=True)
    scope = {'__name__': '__main__'}
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            print(f'Executing notebook cell {i}', flush=True)
            exec(compile(''.join(cell['source']), f'{path.name}:cell-{i}', 'exec'), scope)
    print('First-epoch stability run and final validation completed.', flush=True)


if __name__ == '__main__':
    main()
