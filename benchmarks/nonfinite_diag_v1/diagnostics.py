"""Capture the first optimizer update with nonfinite gradients, then replay it.

The trainer below mirrors stability_v1's BridgeTrainer, with one difference: it checks
gradients after every microbatch (not only at the accumulation boundary). It never
updates weights with bad gradients. When the bad update is complete it saves the
inputs, RNG states and pre-update adapter, replays that update under controlled
variations, and raises DiagnosticComplete.
"""
from contextlib import contextmanager
import math
import re
import time
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback

from report import conclude, layer_origin, num, summarize, write_report

ATTENTION_BACKENDS = {'culprit_sdpa_math': 'MATH',
                      'culprit_sdpa_efficient': 'EFFICIENT_ATTENTION',
                      'culprit_sdpa_cudnn': 'CUDNN_ATTENTION'}


class DiagnosticComplete(Exception):
    """Raised after the bad update is captured and replayed."""


class StopAfterUpdates(TrainerCallback):
    """Stop without changing the scheduler horizon (max_steps would change the LR curve)."""
    def __init__(self, limit):
        self.limit = limit

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.limit:
            control.should_training_stop = True
        return control


def grads_finite(model):
    checks = [torch.isfinite(p.grad).all() for p in model.parameters()
              if p.requires_grad and p.grad is not None]
    return bool(torch.stack(checks).all().item()) if checks else True


def nonfinite_grads(model):
    bad = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        g = p.grad.detach()
        ok = torch.isfinite(g)
        if ok.all():
            continue
        bad.append({'name': name, 'shape': list(g.shape), 'numel': g.numel(),
                    'nan': int(torch.isnan(g).sum()), 'inf': int(torch.isinf(g).sum()),
                    'max_abs_finite': num(g[ok].abs().max()) if ok.any() else None})
    return bad


def environment():
    b = torch.backends.cuda
    flags = {}
    for name in ('flash_sdp_enabled', 'mem_efficient_sdp_enabled', 'math_sdp_enabled', 'cudnn_sdp_enabled'):
        fn = getattr(b, name, None)
        flags[name] = fn() if fn else None
    return {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0), **flags}


@contextmanager
def attention_impl(model, impl):
    if impl is None:
        yield None
        return
    base = model.get_base_model()
    old = base.config._attn_implementation
    def apply(value):
        try:
            base.set_attn_implementation(value)
        except Exception:
            base.config._attn_implementation = value
    apply(impl)
    try:
        yield base.config._attn_implementation
    finally:
        apply(old)


@contextmanager
def sdpa_backend(name):
    if name is None:
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(getattr(SDPBackend, name)):
        yield


def install_probes(model, stats):
    """Record forward max |h| per decoder layer and the gradient flowing back into it."""
    handles = []
    for name, module in model.named_modules():
        match = re.search(r'\.layers\.(\d+)$', name)
        if not match:
            continue
        idx = int(match.group(1))

        def hook(mod, inputs, output, idx=idx):
            h = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(h):
                return
            entry = stats.setdefault(idx, {})
            entry['forward_max_abs'] = num(h.detach().float().abs().amax())
            entry['forward_finite'] = bool(torch.isfinite(h).all())
            if h.requires_grad:
                def grad_hook(g, idx=idx):
                    stats[idx]['grad_max_abs'] = num(g.detach().float().abs().amax())
                    stats[idx]['grad_finite'] = bool(torch.isfinite(g).all())
                h.register_hook(grad_hook)
        handles.append(module.register_forward_hook(hook))
    return handles


class DiagnosticTrainer(Trainer):
    def __init__(self, *args, diag_dir, train_frame, row_lookup, report_base, **kwargs):
        super().__init__(*args, **kwargs)
        self.diag_dir = Path(diag_dir)
        self.train_frame = train_frame
        self.row_lookup = row_lookup
        self.report_base = report_base
        self.window = []
        self.report = None

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        loss = result[0] if return_outputs else result
        self._last_loss = loss.detach()
        return result

    def training_step(self, model, inputs, *args, **kwargs):
        num_items = args[0] if args else kwargs.get('num_items_in_batch')
        record = {
            'microbatch': len(self.window),
            'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
            'inputs': {k: inputs[k].detach().cpu() for k in ('input_ids', 'attention_mask', 'labels')},
            'num_items_in_batch': num_items.detach().cpu() if torch.is_tensor(num_items) else num_items,
        }
        loss = super().training_step(model, inputs, *args, **kwargs)
        record['loss'] = float(self._last_loss.float())
        record['loss_finite'] = math.isfinite(record['loss'])
        record['cumulative_grads_finite'] = grads_finite(model)
        self.window.append(record)
        if self.accelerator.sync_gradients:
            if not all(r['loss_finite'] and r['cumulative_grads_finite'] for r in self.window):
                self.diagnose(model)
                raise DiagnosticComplete(f'Captured nonfinite update {self.state.global_step + 1}')
            self.window = []
        return loss

    # ---- capture -------------------------------------------------------
    def describe_batch(self, record):
        ids, mask = record['inputs']['input_ids'], record['inputs']['attention_mask']
        width, rows = ids.shape[1], []
        for i in range(ids.shape[0]):
            n = int(mask[i].sum())
            matches = [{'train_row': j, 'sentence_id': self.train_frame.iloc[j]['sentence_id'],
                        'label': self.train_frame.iloc[j]['bias_label']}
                       for j in self.row_lookup.get(tuple(ids[i, :n].tolist()), [])]
            rows.append({'position': i, 'tokens': n, 'padding': width - n, 'matches': matches})
        return {'width': width, 'padding_fraction': round(1 - float(mask.sum()) / mask.numel(), 4),
                'examples': rows}

    def diagnose(self, model):
        started = time.perf_counter()
        self.diag_dir.mkdir(parents=True, exist_ok=True)
        cumulative = nonfinite_grads(model)
        first_bad = next((r['microbatch'] for r in self.window
                          if not (r['loss_finite'] and r['cumulative_grads_finite'])), None)
        torch.save(self.window, self.diag_dir / 'bad_update.pt')
        model.zero_grad(set_to_none=True)
        try:
            model.save_pretrained(self.diag_dir / 'adapter_before_update')
            adapter = str(self.diag_dir / 'adapter_before_update')
        except Exception as error:
            adapter = f'save failed: {error!r}'
        report = {
            **self.report_base, 'status': 'captured',
            'optimizer_update': self.state.global_step + 1,
            'learning_rate': self.lr_scheduler.get_last_lr()[0],
            'microbatches': [{'microbatch': r['microbatch'], 'loss': num(r['loss']),
                              'cumulative_grads_finite': r['cumulative_grads_finite'],
                              'num_items_in_batch': num(r['num_items_in_batch']) if r['num_items_in_batch'] is not None else None,
                              'batch': self.describe_batch(r)} for r in self.window],
            'first_nonfinite_microbatch': first_bad,
            'cumulative_nonfinite': summarize(cumulative),
            'cumulative_nonfinite_params': cumulative[:100],
            'saved_inputs': str(self.diag_dir / 'bad_update.pt'), 'saved_adapter': adapter,
            'environment': environment(), 'replays': {},
        }
        write_report(report, self.diag_dir)
        print(f"Captured nonfinite update {report['optimizer_update']}; first bad microbatch {first_bad}",
              flush=True)
        self.run_replays(model, report)
        report['layer_origin'] = layer_origin(report['replays'].get('culprit_layer_probes', {}).get('layers'))
        report['conclusion'] = conclude(report)
        report['diagnostic_seconds'] = time.perf_counter() - started
        write_report(report, self.diag_dir)
        self.report = report

    # ---- replay --------------------------------------------------------
    def run_replays(self, model, report):
        replays = report['replays']

        def run(name, **kwargs):
            try:
                replays[name] = self.replay(model, **kwargs)
            except Exception as error:
                replays[name] = {'finite': None, 'error': f'{type(error).__name__}: {error}'[:500]}
            finally:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            print(f"Replay {name}: finite={replays[name].get('finite')}", flush=True)
            write_report(report, self.diag_dir)

        for record in self.window:
            run(f"microbatch_{record['microbatch']}", records=[record])
        failing = [r for r in self.window if replays[f"microbatch_{r['microbatch']}"].get('finite') is False]
        report['culprit_microbatch'] = failing[0]['microbatch'] if failing else None
        if not failing:
            run('full_update_accumulated', records=self.window)
            return
        culprit = [failing[0]]
        run('culprit_repeat', records=culprit)
        run('culprit_layer_probes', records=culprit, probes=True)
        run('culprit_eval', records=culprit, train=False)
        for name, backend in ATTENTION_BACKENDS.items():
            run(name, records=culprit, backend=backend)
        run('culprit_eager', records=culprit, attn='eager')
        for i in range(culprit[0]['inputs']['input_ids'].shape[0]):
            run(f'culprit_example_{i}_unpadded_train', records=culprit, example=i)
            run(f'culprit_example_{i}_unpadded_eval', records=culprit, example=i, train=False)

    def replay(self, model, records, train=True, attn=None, backend=None, example=None, probes=False):
        model.zero_grad(set_to_none=True)
        layers, losses = {}, []
        handles = install_probes(model, layers) if probes else []
        device = self.args.device
        try:
            with attention_impl(model, attn) as attn_used, sdpa_backend(backend):
                for record in records:
                    torch.set_rng_state(record['cpu_rng'])
                    torch.cuda.set_rng_state(record['cuda_rng'])
                    inputs, num_items = record['inputs'], record['num_items_in_batch']
                    if example is not None:
                        length = int(inputs['attention_mask'][example].sum())
                        inputs = {k: v[example:example + 1, :length] for k, v in inputs.items()}
                        num_items = None
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    if torch.is_tensor(num_items):
                        num_items = num_items.to(device)
                    model.train(train)
                    with self.compute_loss_context_manager():
                        loss = self.compute_loss(model, inputs, num_items_in_batch=num_items)
                    losses.append(float(loss.detach().float()))
                    loss.backward()
        finally:
            for handle in handles:
                handle.remove()
            model.train(True)
        bad = nonfinite_grads(model)
        result = {'finite': not bad and all(math.isfinite(x) for x in losses),
                  'losses': [num(x) for x in losses], 'nonfinite': summarize(bad)}
        if attn:
            result['attention_used'] = attn_used
        if backend:
            result['sdpa_backend'] = backend
        if probes:
            result['layers'] = {str(k): v for k, v in sorted(layers.items())}
        return result
