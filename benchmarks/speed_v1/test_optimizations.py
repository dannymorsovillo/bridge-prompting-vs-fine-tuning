import unittest
from types import SimpleNamespace
import torch
from optimizations import candidate_scores_batched, require_finite_gradients


class FakeModel:
    device = torch.device('cpu')

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep, return_dict):
        # Context-dependent logits exercise candidate offsets and EOS scoring.
        vocabulary = torch.arange(11).float()
        context = input_ids.cumsum(-1)[:, -logits_to_keep:] % 11
        return SimpleNamespace(logits=-(vocabulary[None, None, :] - context[..., None]).abs())


class OptimizationTests(unittest.TestCase):
    def test_candidate_batch_matches_serial_token_scores(self):
        labels = ['a', 'b', 'c']
        ids = {'a': [1, 2, 10], 'b': [3, 4, 10], 'c': [5, 6, 10]}
        model = FakeModel()
        for tokens in [[2], [1, 2, 3, 4, 5]]:
            prompt = torch.tensor([tokens])
            actual = candidate_scores_batched('text', model=model, candidate_ids=ids,
                     prompt_encoder=lambda _: {'input_ids': prompt}, max_input_tokens=20, labels=labels)
            expected = []
            for label in labels:
                target = torch.tensor([ids[label]])
                inputs = torch.cat([prompt, target[:, :-1]], -1)
                logits = model(inputs, torch.ones_like(inputs), False, target.shape[1], True).logits
                expected.append(logits.log_softmax(-1).gather(-1, target[..., None]).sum().item())
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))

    def test_rejects_unequal_answers_and_overlong_prompts(self):
        kwargs = dict(model=FakeModel(), candidate_ids={'a': [1], 'b': [2, 3]},
                      prompt_encoder=lambda _: {'input_ids': torch.tensor([[1, 2]])},
                      max_input_tokens=10, labels=['a', 'b'])
        with self.assertRaises(ValueError):
            candidate_scores_batched('x', **kwargs)
        kwargs['max_input_tokens'] = 1
        with self.assertRaises(ValueError):
            candidate_scores_batched('x', **kwargs)

    def test_gradient_guard(self):
        model = torch.nn.Linear(2, 1)
        model.weight.grad = torch.ones_like(model.weight)
        require_finite_gradients(model)
        for value in [float('nan'), float('inf')]:
            model.weight.grad.fill_(value)
            with self.assertRaises(FloatingPointError):
                require_finite_gradients(model)


if __name__ == '__main__':
    unittest.main()
