"""Qwen 7B prompting pilot and validation; no training or test-set access."""
import argparse
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = 'Qwen/Qwen2.5-7B-Instruct'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Full validation; requires pilot model lock')
    parser.add_argument('--condition', choices=['zero', 'few', 'both'], default='both')
    parser.add_argument('--check', action='store_true', help='Check data and demonstration setup only')
    args = parser.parse_args()
    from scripts.bridge_environment import disable_transformer_engine
    disable_transformer_engine()
    import pandas as pd
    import torch
    from scripts.bridge_helpers import (LABELS, REVISED_SYSTEM_PROMPT, sha256,
        make_candidate_ids, make_prompt_encoder, predict, save_evaluation)
    manifest = json.loads((ROOT / 'data/processed/manifest.json').read_text())
    frames = {}
    for split in ['train', 'validation']:
        path = ROOT / f'data/processed/{split}.csv'
        if sha256(path) != manifest['output_sha256'][path.name]:
            raise ValueError(f'{split} checksum mismatch')
        frames[split] = pd.read_csv(path, dtype=str, keep_default_na=False)
    train, validation = frames['train'], frames['validation']
    orders = json.loads((HERE / 'demonstrations.json').read_text())
    indexed = train.set_index('sentence_id', drop=False)
    cases = []
    if args.condition in ['zero', 'both']:
        cases.append(('zero_shot', []))
    if args.condition in ['few', 'both']:
        for order in orders:
            demos = indexed.loc[order['demonstration_ids']].to_dict('records')
            if set(row['bias_label'] for row in demos) != set(LABELS):
                raise ValueError('Demonstrations must contain one training example per class')
            cases.append((f"few_shot_order_{order['order_number']:02d}", demos))
    if args.check:
        print(f'{MODEL}: {len(validation)} validation rows; {len(cases)} conditions; training-only demonstrations verified.')
        return
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    storage = Path(os.environ.get('BRIDGE_STORAGE_ROOT', str(ROOT))) / 'results/bridge_large_7b'
    storage.mkdir(parents=True, exist_ok=True)
    lock_path = storage / 'model_revision.json'
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock['model_id'] != MODEL:
            raise ValueError('Model revision lock belongs to another model')
    elif args.full:
        raise ValueError('Run the pilot first to pin the model revision')
    else:
        lock = {'model_id': MODEL, 'revision': model_info(MODEL).sha}
        # Exclusive creation prevents two pilots silently choosing different pins.
        with lock_path.open('x') as handle:
            json.dump(lock, handle, indent=2)
    run_dir = storage / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_dir.mkdir()
    print('Results:', run_dir, flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('Run on an allocated CUDA GPU')
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=lock['revision'])
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=lock['revision'],
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        dtype=torch.bfloat16, device_map={'': torch.cuda.current_device()}, attn_implementation='sdpa')
    model.eval()
    candidates = make_candidate_ids(tokenizer)
    # Pilot: 12 fixed random examples per class; no model-score-based selection.
    sample = validation if args.full else pd.concat([
        validation[validation.bias_label == label].sample(n=12, random_state=42) for label in LABELS])
    aggregate = []
    for name, demos in cases:
        directory = run_dir / name
        directory.mkdir()
        encoder = make_prompt_encoder(tokenizer, demos, REVISED_SYSTEM_PROMPT)
        # Length check covers all validation rows, including pilot-unseen long prompts.
        lengths = [encoder(text)['input_ids'].shape[1] for text in validation.text]
        if max(lengths) > 4096:
            raise ValueError(f'{name}: prompt exceeds 4096 tokens; no truncation allowed')
        config = {'condition': 'large_' + name + '_revised_definition', 'status': 'evaluating',
            'evaluation_scope': 'full_validation' if args.full else 'pilot', 'split': 'validation',
            'n': len(sample), 'model': lock, 'seed': 42, 'system_prompt': REVISED_SYSTEM_PROMPT,
            'prompt_version': 'revised_antibias_v1', 'demonstration_seed': 45 if demos else None,
            'demonstration_ids': [d['sentence_id'] for d in demos],
            'demonstration_labels': [d['bias_label'] for d in demos],
            'dataset_revision': manifest['revision'],
            'train_sha256': manifest['output_sha256']['train.csv'],
            'validation_sha256': manifest['output_sha256']['validation.csv'],
            'manifest_sha256': sha256(ROOT / 'data/processed/manifest.json'),
            'precision': '4-bit NF4 + double quantization, BF16 compute', 'attention': 'sdpa',
            'max_input_tokens': 4096, 'max_observed_prompt_tokens': max(lengths),
            'truncation': 'none', 'batch_size': 1, 'prediction_method': 'candidate_label_scoring',
            'candidate_token_ids': candidates, 'answer_end_token_id': tokenizer.eos_token_id,
            'score_rule': 'sum of conditional log probabilities, including answer end',
            'normalization': 'softmax over the three candidate scores', 'length_normalization': False,
            'candidate_forward_passes_per_example': 3, 'gpu': torch.cuda.get_device_name(0),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'versions': {k: metadata.version(k) for k in ['torch', 'transformers', 'bitsandbytes', 'accelerate']}}
        (directory / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
        sample[['sentence_id', 'group_id']].to_csv(directory / 'validation_sample_ids.csv', index=False)
        kwargs = dict(model=model, candidate_ids=candidates, prompt_encoder=encoder, max_input_tokens=4096)
        for text in sample.text.head(3):
            predict(text, **kwargs)
        torch.cuda.reset_peak_memory_stats(model.device)
        rows = []
        start = time.perf_counter()
        try:
            for i, example in enumerate(sample.to_dict('records')):
                rows.append({**example, **predict(example['text'], **kwargs)})
                if (i + 1) % 20 == 0 or i + 1 == len(sample):
                    print(f'{name}: Completed {i + 1}/{len(sample)}', flush=True)
            config['evaluation_wall_seconds'] = time.perf_counter() - start
            frame = pd.DataFrame(rows)
            frame.to_csv(directory / 'predictions.csv', index=False)
            metrics = save_evaluation(frame, directory, config,
                train_label_counts=manifest['label_counts']['train'], device=model.device)
            aggregate.append({'condition': name, **metrics})
            pd.DataFrame(aggregate).to_csv(run_dir / 'comparison.csv', index=False)
        except Exception:
            config['status'] = 'failed'
            (directory / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
            raise
    print('7B validation evaluation completed.', flush=True)


if __name__ == '__main__':
    main()
