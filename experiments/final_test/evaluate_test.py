"""Final held-out test evaluation of the frozen BRIDGE conditions.

Scores the test split once with the conditions fixed in conditions.json:
3B zero-shot, 3B few-shot (six demonstration orders), 3B QLoRA alpha 32
(three seeds' best validation adapters), 7B zero-shot and 7B few-shot. Uses
the same revised prompt, candidate-label scoring, NF4/BF16 precision and SDPA
attention as validation. No training, tuning or selection happens here.
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = json.loads((HERE / 'conditions.json').read_text())
MAX_INPUT_TOKENS = 4096


def storage_root():
    return Path(os.environ.get('BRIDGE_STORAGE_ROOT', str(ROOT))).expanduser().resolve()


def load_split(split, manifest):
    import pandas as pd
    from scripts.bridge_helpers import sha256
    path = ROOT / f'data/processed/{split}.csv'
    if sha256(path) != manifest['output_sha256'][path.name]:
        raise ValueError(f'{split}.csv checksum does not match manifest.json')
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def adapter_records():
    """Resolve each frozen adapter and confirm it is the alpha-32 run recorded in results."""
    records = []
    for entry in CONFIG['qlora_adapters']:
        run_config = None
        for base in [storage_root(), ROOT]:
            path = base / 'results/bridge_qlora' / entry['run_id'] / 'run_config.json'
            if path.exists():
                run_config = json.loads(path.read_text())
                break
        if run_config is None:
            raise FileNotFoundError(f"run_config.json for {entry['run_id']} not found")
        checks = {
            'status': run_config.get('status') == 'complete',
            'slurm_job_id': str(run_config.get('slurm_job_id')) == entry['slurm_job_id'],
            'seed': run_config['training_config']['seed'] == entry['seed'],
            'lora_alpha': run_config['lora']['lora_alpha'] == 32,
            'lora_r': run_config['lora']['r'] == 8,
            'prompt': run_config['system_prompt'] == revised_prompt(),
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"{entry['name']}: run_config mismatch on {failed}")
        records.append({**entry, 'adapter_dir': run_config['adapter_dir'],
                        'model_revision': run_config['model']['revision']})
    return records


def revised_prompt():
    from scripts.bridge_helpers import REVISED_SYSTEM_PROMPT
    return REVISED_SYSTEM_PROMPT


def build_cases(model_size, train, selected):
    from scripts.bridge_helpers import LABELS
    orders = json.loads((ROOT / CONFIG['demonstrations']).read_text())
    indexed = train.set_index('sentence_id', drop=False)
    cases = [('zero_shot', [], None)]
    for order in orders:
        demos = indexed.loc[order['demonstration_ids']].to_dict('records')
        if {row['bias_label'] for row in demos} != set(LABELS):
            raise ValueError('Demonstrations must contain one training example per class')
        cases.append((f"few_shot_order_{order['order_number']:02d}", demos, None))
    if model_size == 'small':
        cases += [(record['name'], [], record) for record in adapter_records()]
    return [case for case in cases if selected == 'all'
            or (selected == 'prompting' and case[2] is None)
            or (selected == 'qlora' and case[2] is not None)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['small', 'large'], required=True,
                        help='small = Qwen2.5-3B (prompting + QLoRA); large = Qwen2.5-7B (prompting)')
    parser.add_argument('--conditions', choices=['all', 'prompting', 'qlora'], default='all')
    parser.add_argument('--split', choices=['test', 'validation'], default='test',
                        help='validation reproduces earlier scores as a pre-flight check')
    parser.add_argument('--check', action='store_true',
                        help='Verify data, demonstrations and adapter records; no model is loaded')
    parser.add_argument('--allow-rerun', action='store_true',
                        help='Permit a second test evaluation of the same model (recorded in run_config)')
    args = parser.parse_args()
    if args.model == 'large' and args.conditions == 'qlora':
        parser.error('The 7B model has no QLoRA condition')

    from scripts.bridge_environment import disable_transformer_engine
    disable_transformer_engine()
    manifest = json.loads((ROOT / 'data/processed/manifest.json').read_text())
    train = load_split('train', manifest)
    frame = load_split(args.split, manifest)
    cases = build_cases(args.model, train, args.conditions)
    lock_file = ROOT / CONFIG[f'{args.model}_revision_lock']
    lock = json.loads(lock_file.read_text())
    if lock['model_id'] != CONFIG[f'{args.model}_model']:
        raise ValueError('Model revision lock belongs to another model')
    for _, _, record in cases:
        if record and record['model_revision'] != lock['revision']:
            raise ValueError(f"{record['name']} was trained on another model revision")
    if args.check:
        print(f"{lock['model_id']}@{lock['revision'][:12]}: {len(frame)} {args.split} rows; "
              f"{len(cases)} conditions: {', '.join(name for name, _, _ in cases)}")
        for _, _, record in cases:
            if record:
                print(f"  {record['name']}: job {record['slurm_job_id']}, adapter {record['adapter_dir']}")
        print('Checks passed. No model loaded.')
        return

    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from scripts.bridge_helpers import (make_candidate_ids, make_prompt_encoder, predict,
                                        save_evaluation, sha256)

    out_root = storage_root() / f'results/bridge_{args.split}_final'
    out_root.mkdir(parents=True, exist_ok=True)
    marker = out_root / f'{args.model}_{args.conditions}_completed.json'
    if args.split == 'test' and marker.exists() and not args.allow_rerun:
        raise SystemExit(f'{marker} exists: this test evaluation already ran. '
                         'Pass --allow-rerun only for a documented reason.')
    if not torch.cuda.is_available():
        raise RuntimeError('Run on an allocated CUDA GPU')
    # Match the training fix; batch size 1 has no padding, so scores are unaffected.
    torch.backends.cuda.enable_cudnn_sdp(False)
    run_dir = out_root / f"{args.model}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir.mkdir()
    print('Results:', run_dir, flush=True)

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(lock['model_id'], revision=lock['revision'])
    model = AutoModelForCausalLM.from_pretrained(
        lock['model_id'], revision=lock['revision'],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
        dtype=torch.bfloat16, device_map={'': torch.cuda.current_device()},
        attn_implementation='sdpa')
    model.eval()
    candidates = make_candidate_ids(tokenizer)
    prompt = revised_prompt()
    versions = {k: metadata.version(k) for k in
                ['torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate']}
    aggregate = []
    for name, demos, record in cases:
        if record:
            from peft import PeftModel
            if not hasattr(model, 'peft_config'):
                model = PeftModel.from_pretrained(model, record['adapter_dir'],
                                                  adapter_name=record['name'])
            else:
                model.load_adapter(record['adapter_dir'], adapter_name=record['name'])
            model.set_adapter(record['name'])
            model.eval()
        directory = run_dir / name
        directory.mkdir()
        encoder = make_prompt_encoder(tokenizer, demos, prompt)
        lengths = [encoder(text)['input_ids'].shape[1] for text in frame.text]
        if max(lengths) > MAX_INPUT_TOKENS:
            raise ValueError(f'{name}: prompt exceeds {MAX_INPUT_TOKENS} tokens; no truncation allowed')
        prefix = 'small' if args.model == 'small' else 'large'
        config = {
            'condition': f'{prefix}_{name}_revised_definition', 'status': 'evaluating',
            'split': args.split, 'n': len(frame), 'model': lock, 'seed': 42,
            'system_prompt': prompt, 'prompt_version': CONFIG['prompt_version'],
            'demonstration_ids': [d['sentence_id'] for d in demos],
            'demonstration_labels': [d['bias_label'] for d in demos],
            'adapter': record, 'conditions_file': 'experiments/final_test/conditions.json',
            'conditions_sha256': sha256(HERE / 'conditions.json'),
            'dataset_revision': manifest['revision'],
            f'{args.split}_sha256': manifest['output_sha256'][f'{args.split}.csv'],
            'manifest_sha256': sha256(ROOT / 'data/processed/manifest.json'),
            'precision': '4-bit NF4 + double quantization, BF16 compute', 'attention': 'sdpa',
            'sdpa_cudnn_enabled': torch.backends.cuda.cudnn_sdp_enabled(),
            'max_input_tokens': MAX_INPUT_TOKENS, 'max_observed_prompt_tokens': max(lengths),
            'truncation': 'none', 'batch_size': 1, 'prediction_method': 'candidate_label_scoring',
            'candidate_token_ids': candidates, 'answer_end_token_id': tokenizer.eos_token_id,
            'score_rule': 'sum of conditional log probabilities, including answer end',
            'normalization': 'softmax over the three candidate scores', 'length_normalization': False,
            'candidate_forward_passes_per_example': 3, 'gpu': torch.cuda.get_device_name(0),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'allow_rerun': args.allow_rerun,
            'versions': versions}
        (directory / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
        frame[['sentence_id', 'group_id']].to_csv(directory / f'{args.split}_sample_ids.csv', index=False)
        kwargs = dict(model=model, candidate_ids=candidates, prompt_encoder=encoder,
                      max_input_tokens=MAX_INPUT_TOKENS)
        # Warm up on training text so no extra test forward passes occur.
        for text in train.text.head(3):
            predict(text, **kwargs)
        torch.cuda.reset_peak_memory_stats(model.device)
        rows = []
        start = time.perf_counter()
        try:
            for i, example in enumerate(frame.to_dict('records')):
                rows.append({**example, **predict(example['text'], **kwargs)})
                if (i + 1) % 100 == 0 or i + 1 == len(frame):
                    print(f'{name}: Completed {i + 1}/{len(frame)}', flush=True)
            config['evaluation_wall_seconds'] = time.perf_counter() - start
            results = pd.DataFrame(rows)
            results.to_csv(directory / 'predictions.csv', index=False)
            metrics = save_evaluation(results, directory, config,
                                      train_label_counts=manifest['label_counts']['train'],
                                      device=model.device)
            aggregate.append({'condition': name, **metrics})
            pd.DataFrame(aggregate).to_csv(run_dir / 'comparison.csv', index=False)
        except Exception:
            config['status'] = 'failed'
            (directory / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
            raise
    if args.split == 'test':
        marker.write_text(json.dumps({'run_dir': str(run_dir),
                                      'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                                      'completed_utc': datetime.now(timezone.utc).isoformat()},
                                     indent=2) + '\n')
    print(f'Final {args.split} evaluation completed for {args.model} ({args.conditions}).', flush=True)


if __name__ == '__main__':
    main()
