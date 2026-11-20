import json
import tempfile
import unittest
from pathlib import Path

from report import conclude, layer_origin, summarize, write_report


def bad(name, nan=1, inf=0):
    return {'name': name, 'nan': nan, 'inf': inf}


class ReportTests(unittest.TestCase):
    def test_summarize_layers_and_modules(self):
        s = summarize([bad('base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight'),
                       bad('base_model.model.model.layers.17.mlp.down_proj.lora_B.default.weight', 0, 4)])
        self.assertEqual((s['lowest_layer'], s['highest_layer'], s['nan'], s['inf']), (3, 17, 1, 4))
        self.assertEqual(s['modules'], {'q_proj.lora_A': 1, 'down_proj.lora_B': 1})

    def test_layer_origin_uses_highest_bad_gradient(self):
        layers = {'0': {'grad_finite': False, 'forward_finite': True},
                  '20': {'grad_finite': False, 'forward_finite': True},
                  '21': {'grad_finite': True, 'forward_finite': True}}
        self.assertEqual(layer_origin(layers)['backward_origin_layer'], 20)

    def test_kernel_conclusion(self):
        report = {'status': 'captured', 'culprit_microbatch': 2, 'replays': {
            'microbatch_0': {'finite': True}, 'microbatch_2': {'finite': False},
            'culprit_repeat': {'finite': False}, 'culprit_sdpa_math': {'finite': True},
            'culprit_eager': {'finite': True}, 'culprit_sdpa_efficient': {'finite': False},
            'culprit_example_0_unpadded_train': {'finite': True}}}
        text = ' '.join(conclude(report))
        self.assertIn('attention kernel', text)
        self.assertIn('deterministic', text)
        self.assertIn('padded', text)

    def test_not_reproduced(self):
        self.assertIn('did not reproduce', conclude({'status': 'not_reproduced', 'max_updates': 80})[0])

    def test_write_report_is_valid_json(self):
        with tempfile.TemporaryDirectory() as d:
            write_report({'status': 'captured', 'replays': {'microbatch_0': {'finite': None, 'error': 'x'}},
                          'conclusion': ['ok']}, d)
            json.loads((Path(d) / 'report.json').read_text())
            self.assertIn('## Conclusion', (Path(d) / 'report.md').read_text())


if __name__ == '__main__':
    unittest.main()
