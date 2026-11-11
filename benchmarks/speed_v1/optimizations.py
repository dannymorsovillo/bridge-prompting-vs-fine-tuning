"""Isolated benchmark helpers; never imported by production jobs."""
import torch


def require_finite_gradients(model):
    checks = [torch.isfinite(p.grad).all() for p in model.parameters()
              if p.requires_grad and p.grad is not None]
    if checks and not torch.stack(checks).all().item():
        raise FloatingPointError('Nonfinite gradients before optimizer update')


def candidate_scores_batched(text, *, model, candidate_ids, prompt_encoder,
                             max_input_tokens, labels):
    """Score three equal-length answers together, without cross-example padding.

    Keeps the serial evaluator's sum of token log probabilities including EOS.
    Reject unequal candidate lengths instead of silently changing scoring.
    """
    model.eval()
    prompt = prompt_encoder(text)['input_ids'].to(model.device)
    if prompt.shape[1] > max_input_tokens:
        raise ValueError('Prompt exceeds token budget')
    if len({len(candidate_ids[label]) for label in labels}) != 1:
        raise ValueError('Candidate batching requires equal answer lengths')
    targets = torch.tensor([candidate_ids[label] for label in labels], device=model.device)
    inputs = torch.cat([prompt.expand(len(labels), -1), targets[:, :-1]], dim=1)
    with torch.inference_mode():
        logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                       use_cache=False, logits_to_keep=targets.shape[1],
                       return_dict=True).logits
        scores = logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(-1)
        if not torch.isfinite(scores).all().item():
            raise FloatingPointError('Nonfinite batched candidate scores')
    return scores.cpu().tolist()
