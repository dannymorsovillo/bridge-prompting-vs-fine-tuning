"""Exercise the notebook's actual guards without loading Transformers or a GPU."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class BaseTrainer:
    def training_step(self, model, inputs, *args, **kwargs):
        return inputs

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        return (inputs, {}) if return_outputs else inputs


class TrainingGuardTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'src' / 'bridge_qlora_deltaai.ipynb'
        cells = json.loads(path.read_text())['cells']
        source = next(''.join(c['source']) for c in cells
                      if 'class BridgeTrainer(Trainer):' in ''.join(c['source']))
        cls = next(node for node in ast.parse(source).body
                   if isinstance(node, ast.ClassDef) and node.name == 'BridgeTrainer')
        cls.body = [node for node in cls.body if node.name in {'training_step', 'compute_loss'}]
        scope = {'Trainer': BaseTrainer, 'torch': torch}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), scope)
        self.trainer = scope['BridgeTrainer']()
        self.trainer.state = SimpleNamespace(global_step=0)
        self.trainer.accelerator = SimpleNamespace(sync_gradients=False)
        self.model = torch.nn.Linear(2, 1)

    def test_gradient_scan_only_at_update_boundary(self):
        self.model.weight.grad = torch.full_like(self.model.weight, float('nan'))
        self.trainer.training_step(self.model, torch.tensor(1.))
        self.trainer.accelerator.sync_gradients = True
        with self.assertRaises(FloatingPointError):
            self.trainer.training_step(self.model, torch.tensor(1.))
        self.model.weight.grad.fill_(1.)
        self.trainer.training_step(self.model, torch.tensor(1.))

    def test_loss_guard_preserves_outputs_and_rejects_nonfinite(self):
        value = torch.tensor(1.)
        self.assertIs(self.trainer.compute_loss(self.model, value), value)
        self.assertIs(self.trainer.compute_loss(self.model, value, return_outputs=True)[0], value)
        for bad in [float('nan'), float('inf')]:
            with self.assertRaises(FloatingPointError):
                self.trainer.compute_loss(self.model, torch.tensor(bad))
