"""Pre-registered analysis of the final test predictions.

Paired bootstrap of macro-F1 differences that resamples duplicate groups
(group_id), 10,000 resamples, 95% percentile intervals, and the 0.02 macro-F1
comparability margin fixed in conditions.json before test scoring. QLoRA is
summarized as the mean over its three seeds and few-shot as the mean over its
six demonstration orders, recomputed inside every resample. Runs locally on
the saved predictions; no model is loaded.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = ['harmful', 'harmless', 'antibias']
CONFIG = json.loads((HERE / 'conditions.json').read_text())
MARGIN = CONFIG['comparable_margin_macro_f1']
RESAMPLES = 10_000
SEED = 42

FAMILIES = {
    'small_zero_shot': ['small/zero_shot'],
    'small_few_shot': [f'small/few_shot_order_{i:02d}' for i in range(1, 7)],
    'small_qlora_alpha32': [f'small/{a["name"]}' for a in CONFIG['qlora_adapters']],
    'large_zero_shot': ['large/zero_shot'],
    'large_few_shot': [f'large/few_shot_order_{i:02d}' for i in range(1, 7)],
}
PRIMARY = [('small_qlora_alpha32', other) for other in
           ['small_zero_shot', 'small_few_shot', 'large_zero_shot', 'large_few_shot']]
SECONDARY = [('large_zero_shot', 'small_zero_shot'), ('large_few_shot', 'small_few_shot'),
             ('small_few_shot', 'small_zero_shot'), ('large_few_shot', 'large_zero_shot')]


def latest_run(model):
    marker = ROOT / f'results/bridge_test_final/{model}_all_completed.json'
    return ROOT / 'results/bridge_test_final' / Path(json.loads(marker.read_text())['run_dir']).name


def load_predictions():
    frames, reference = {}, None
    for model in ['small', 'large']:
        run = latest_run(model)
        for directory in sorted(p for p in run.iterdir() if p.is_dir()):
            config = json.loads((directory / 'run_config.json').read_text())
            assert config['split'] == 'test' and config['status'] == 'complete'
            frame = pd.read_csv(directory / 'predictions.csv', dtype=str, keep_default_na=False)
            frame = frame.sort_values('sentence_id').reset_index(drop=True)
            if reference is None:
                reference = frame[['sentence_id', 'group_id', 'bias_label', 'is_augmented', 'source']]
            assert frame['sentence_id'].equals(reference['sentence_id'])
            frames[f'{model}/{directory.name}'] = frame['prediction'].to_numpy()
    return reference, frames


def group_confusions(reference, predictions, groups):
    """Per-group 3x3 confusion counts flattened to 9 columns."""
    truth = reference['bias_label'].map(LABELS.index).to_numpy()
    pred = pd.Series(predictions).map(LABELS.index).to_numpy()
    cell = truth * 3 + pred
    out = np.zeros((len(groups), 9))
    np.add.at(out, (reference['group_index'].to_numpy(), cell), 1)
    return out


def macro_f1(confusion):
    """confusion: (..., 9) counts -> macro-F1 over three classes."""
    c = confusion.reshape(*confusion.shape[:-1], 3, 3)
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    precision_den = c.sum(axis=-2)
    recall_den = c.sum(axis=-1)
    f1_den = precision_den + recall_den
    f1 = np.divide(2 * tp, f1_den, out=np.zeros_like(tp, dtype=float), where=f1_den > 0)
    return f1.mean(axis=-1)


def verdict(low, high):
    if -MARGIN <= low and high <= MARGIN:
        return 'comparable'
    if low > 0 or high < 0:
        return 'better' if low > 0 else 'worse'
    return 'inconclusive'


def analyze(reference, frames, mask=None, resamples=RESAMPLES):
    ref = reference if mask is None else reference[mask].reset_index(drop=True)
    preds = frames if mask is None else {k: v[mask] for k, v in frames.items()}
    groups = pd.Index(ref['group_id'].unique())
    ref = ref.assign(group_index=groups.get_indexer(ref['group_id']))
    confusions = {k: group_confusions(ref, v, groups) for k, v in preds.items()}
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=resamples)
    point, boot = {}, {}
    for family, members in FAMILIES.items():
        point[family] = np.mean([macro_f1(confusions[m].sum(axis=0)) for m in members])
        boot[family] = np.mean([macro_f1(weights @ confusions[m]) for m in members], axis=0)
    rows = []
    for kind, pairs in [('primary', PRIMARY), ('secondary', SECONDARY)]:
        for a, b in pairs:
            diff = boot[a] - boot[b]
            low, high = np.percentile(diff, [2.5, 97.5])
            rows.append({'kind': kind, 'condition': a, 'versus': b,
                         'macro_f1': point[a], 'versus_macro_f1': point[b],
                         'difference': point[a] - point[b], 'ci_low': low, 'ci_high': high,
                         'verdict': verdict(low, high)})
    families = pd.DataFrame([{'family': f, 'macro_f1': point[f],
                              'ci_low': np.percentile(boot[f], 2.5),
                              'ci_high': np.percentile(boot[f], 97.5),
                              'members': len(FAMILIES[f])} for f in FAMILIES])
    return families, pd.DataFrame(rows), len(ref), len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(ROOT / 'results/bridge_test_final/analysis'))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reference, frames = load_predictions()
    summary = {'margin': MARGIN, 'resamples': RESAMPLES, 'seed': SEED,
               'interval': '95% percentile, group_id resampled', 'views': {}}
    views = {'all': None,
             'natural_only': (reference['is_augmented'] == 'no').to_numpy(),
             'generated_only': (reference['is_augmented'] == 'yes').to_numpy()}
    for view, mask in views.items():
        families, comparisons, n, groups = analyze(reference, frames, mask)
        families.to_csv(out / f'families_{view}.csv', index=False)
        comparisons.to_csv(out / f'comparisons_{view}.csv', index=False)
        labels_present = sorted((reference if mask is None else reference[mask])['bias_label'].unique())
        summary['views'][view] = {'n': n, 'groups': groups, 'labels_present': labels_present,
                                  'macro_f1_note': None if len(labels_present) == 3 else
                                  'absent classes score F1 0 (sklearn zero_division=0), so macro-F1 is capped; interpret accuracy instead'}
        print(f'\n== {view}: n={n}, groups={groups}')
        print(families.round(4).to_string(index=False))
        print(comparisons.round(4).to_string(index=False))
    per_condition = []
    for name, pred in frames.items():
        run = latest_run(name.split('/')[0]) / name.split('/')[1]
        metrics = json.loads((run / 'metrics.json').read_text())
        per_class = pd.read_csv(run / 'per_class.csv').set_index('label')['f1']
        per_condition.append({'condition': name, 'accuracy': metrics['accuracy'],
                              'macro_f1': metrics['macro_f1'],
                              **{f'f1_{k}': per_class[k] for k in LABELS},
                              'median_latency_seconds': metrics['median_latency_seconds'],
                              'peak_reserved_gib': metrics['peak_reserved_gib']})
    pd.DataFrame(per_condition).to_csv(out / 'per_condition.csv', index=False)
    (out / 'analysis_config.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nSaved:', out)


if __name__ == '__main__':
    main()
