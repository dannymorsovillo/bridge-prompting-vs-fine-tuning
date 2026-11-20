"""Pure-Python summaries for the nonfinite-gradient diagnostic (no torch needed)."""
from collections import Counter
import json
import math
import re
from pathlib import Path

LAYER = re.compile(r'\.layers\.(\d+)\.')
MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
ATTENTION_REPLAYS = ('culprit_sdpa_math', 'culprit_sdpa_efficient', 'culprit_sdpa_cudnn', 'culprit_eager')


def num(value):
    """JSON-safe float: NaN/Inf become strings instead of invalid JSON tokens."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else str(value)


def layer_of(name):
    match = LAYER.search(name)
    return int(match.group(1)) if match else None


def module_of(name):
    module = next((m for m in MODULES if f'.{m}.' in name), 'other')
    part = 'lora_A' if 'lora_A' in name else 'lora_B' if 'lora_B' in name else ''
    return f'{module}.{part}' if part else module


def summarize(bad):
    """Collapse a list of nonfinite-parameter records into counts and layer range."""
    layers = [layer for layer in (layer_of(b['name']) for b in bad) if layer is not None]
    return {
        'params': len(bad),
        'nan': sum(b['nan'] for b in bad),
        'inf': sum(b['inf'] for b in bad),
        'highest_layer': max(layers, default=None),
        'lowest_layer': min(layers, default=None),
        'modules': dict(Counter(module_of(b['name']) for b in bad)),
    }


def layer_origin(layers):
    """Backprop runs top-down, so the highest layer with a nonfinite gradient is the origin."""
    if not layers:
        return None
    bad_grad = [int(k) for k, v in layers.items() if v.get('grad_finite') is False]
    bad_fwd = [int(k) for k, v in layers.items() if v.get('forward_finite') is False]
    return {'backward_origin_layer': max(bad_grad, default=None),
            'first_forward_nonfinite_layer': min(bad_fwd, default=None)}


def conclude(report):
    """Turn replay outcomes into plain-language findings. Each line is evidence, not proof."""
    if report.get('status') != 'captured':
        return [f"No nonfinite loss or gradients within {report.get('max_updates')} updates. "
                'The failure did not reproduce, so it is likely nondeterministic (GPU kernel '
                'or atomics). Rerun once more before changing the configuration.']
    replays = report.get('replays', {})

    def finite(name):
        return replays.get(name, {}).get('finite')

    lines = []
    errored = [n for n, r in replays.items() if r.get('finite') is None]
    microbatches = sorted(n for n in replays if n.startswith('microbatch_'))
    failing = [n for n in microbatches if finite(n) is False]
    if not failing:
        if finite('full_update_accumulated') is False:
            lines.append('Each microbatch is finite alone, but the accumulated update is not: '
                         'gradients overflow only when summed across microbatches.')
        else:
            lines.append('No replay reproduced the nonfinite gradients. The original failure is '
                         'nondeterministic; a rerun may not hit it at the same update.')
        if errored:
            lines.append('Replays that errored: ' + ', '.join(errored) + '.')
        return lines

    lines.append('Microbatch(es) that reproduce nonfinite gradients on their own: '
                 + ', '.join(n.split('_')[1] for n in failing) + f" (culprit: {report.get('culprit_microbatch')}).")
    if finite('culprit_repeat') is False:
        lines.append('The failure repeats with the same RNG state, so it is deterministic.')
    elif finite('culprit_repeat') is True:
        lines.append('A repeat with the same RNG state was finite: the failure is intermittent.')

    if finite('culprit_eval') is True:
        lines.append('Finite without dropout (eval mode): the specific LoRA dropout mask is involved.')
    elif finite('culprit_eval') is False:
        lines.append('Still nonfinite without dropout: dropout is not required for the failure.')

    fixed = [n for n in ATTENTION_REPLAYS if finite(n) is True]
    broken = [n for n in ATTENTION_REPLAYS if finite(n) is False]
    if fixed:
        lines.append('Finite with: ' + ', '.join(fixed) + '. Nonfinite with: '
                     + (', '.join(broken) or 'none of the alternatives')
                     + '. This points to the attention kernel that default SDPA picks.')
    elif broken:
        lines.append('Nonfinite under every attention path tested: the attention kernel is not the cause.')

    examples = sorted(n for n in replays if n.startswith('culprit_example_'))
    bad_examples = [n for n in examples if finite(n) is False]
    if examples and not bad_examples and not [n for n in examples if finite(n) is None]:
        lines.append('Every culprit example is finite alone with no padding: points to the padded '
                     'batch (padding and masking), not to any single example.')
    elif bad_examples:
        lines.append('Fails even alone with no padding: ' + ', '.join(bad_examples)
                     + '. A specific example triggers it regardless of batch size.')

    origin = report.get('layer_origin') or {}
    if origin.get('backward_origin_layer') is not None:
        lines.append(f"Layer probes: nonfinite gradients start at decoder layer {origin['backward_origin_layer']}"
                     + (f"; forward activations already nonfinite at layer {origin['first_forward_nonfinite_layer']}."
                        if origin.get('first_forward_nonfinite_layer') is not None else '; forward activations finite.'))
    if errored:
        lines.append('Replays that errored (see report.json): ' + ', '.join(errored) + '.')
    return lines


def write_report(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'report.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    lines = ['# Nonfinite-gradient diagnostic', '',
             f"Status: **{report.get('status')}**  ", f"Slurm job: {report.get('slurm_job_id')}  ",
             f"Optimizer update: {report.get('optimizer_update')}  ",
             f"Learning rate at failure: {report.get('learning_rate')}", '']
    if report.get('microbatches'):
        lines += ['## Bad update', '', '| Microbatch | Loss | Grads finite after | Tokens (padding) |',
                  '|---|---|---|---|']
        for mb in report['microbatches']:
            toks = ', '.join(f"{e['tokens']} ({e['padding']})" for e in mb['batch']['examples'])
            lines.append(f"| {mb['microbatch']} | {mb['loss']} | {mb['cumulative_grads_finite']} | {toks} |")
        lines += ['', f"First microbatch with nonfinite values: {report.get('first_nonfinite_microbatch')}",
                  f"Accumulated nonfinite gradients: `{json.dumps(report.get('cumulative_nonfinite'))}`", '']
    if report.get('replays'):
        lines += ['## Replays', '', '| Replay | Finite | Losses | Nonfinite params | Layers | Error |',
                  '|---|---|---|---|---|---|']
        for name, r in report['replays'].items():
            s = r.get('nonfinite') or {}
            layers = f"{s.get('lowest_layer')}–{s.get('highest_layer')}" if s.get('params') else ''
            lines.append(f"| {name} | {r.get('finite')} | {r.get('losses', '')} | {s.get('params', '')} "
                         f"| {layers} | {r.get('error', '')} |")
        lines.append('')
    lines += ['## Conclusion', ''] + [f'- {line}' for line in report.get('conclusion', [])] + ['']
    (directory / 'report.md').write_text('\n'.join(lines))
