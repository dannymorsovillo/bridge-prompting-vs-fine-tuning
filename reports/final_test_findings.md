# BRIDGE final test findings

This report covers the final test of all five approaches on the BRIDGE test
set. The test set was used only once, on 2026-11-30. Before running it, we
locked in every setting, the models to test and the rules for judging the
results.

## Main result

The fine-tuned small model is clearly the best.

- **Fine-tuned 3B model (QLoRA):** 0.851 macro-F1. This is the average of
  three training runs, and they barely differed (spread of 0.004).
- **Prompting the same 3B model:** about 0.25 lower.
- **Best prompted 7B model (zero-shot):** 0.649, which is 0.20 lower.

The fine-tuned model scored the same on test as on validation (0.851), so we
didn't accidentally tune it to the validation set.

**Answers to the research questions:**

The task is classifying a text's **stance** toward social bias (harmful,
harmless or antibias), not its sentiment. The label depends on the position
the text takes, not its tone: a calmly worded discriminatory law is harmful,
and an angry post condemning discrimination is antibias.

1. **For classifying stance toward social bias, does fine-tuning help the
   small model over prompting alone?** Yes, by a lot. It is 0.265 better than
   zero-shot and 0.249 better than few-shot.
2. **Can a fine-tuned 3B model match or beat a prompted 7B model on a task
   where the label depends on stance rather than tone?** It is better, not
   just comparable. It beats both 7B approaches by about ten
   times our 0.02 "comparable" margin:
   - **vs 7B zero-shot:** +0.202 (95% range +0.178 to +0.226), about 9 to 11
     times the margin.
   - **vs 7B few-shot:** +0.241 (95% range +0.219 to +0.262), about 11 to 13
     times the margin.
3. **Does the benefit differ by kind of text and by label?** Yes. The gain is
   largest on legal and government text, where the wording is neutral but the
   stance isn't (Jim Crow laws: 0.88 vs 0.60 accuracy against 7B zero-shot;
   redlining records: 0.95 vs 0.64). On social media posts (Social Bias
   Frames), where harmful content is usually obvious, the 7B model does just as
   well (0.88 vs 0.88). By label, the biggest difference is antibias: the 7B
   model called 197 of 504 antibias excerpts harmless, and the fine-tuned model
   reached 0.86 antibias F1 vs 0.55. This question is descriptive, because some
   sources lean heavily toward one label (see Results by source).
4. **What does it cost?** Fine-tuning takes about 5 GPU hours per training run.
   The small model then uses about half the GPU memory of the large one, but in
   our setup it was about twice as slow per example (see Speed and memory).

## How we tested

- **Test data:** 1,857 excerpts (768 harmful, 585 harmless, 504 antibias). Some
  excerpts are near-copies of each other, and we grouped these into 1,822
  groups. We checked that the data files matched the original versions.
- **The five approaches:**
  - **3B zero-shot and 7B zero-shot:** the model gets only the instructions.
  - **3B few-shot and 7B few-shot:** the model also sees three labelled
    examples from the training data. We tried all six orders of those examples
    and report the average.
  - **3B QLoRA:** the 3B model fine-tuned on the training data (alpha 32, rank
    8). We trained it three times with different random seeds (42, 43, 44) and
    report the average.
- **Same conditions for everyone:** every approach used the same prompt, the
  same way of picking the answer, the same 4-bit model loading, and no cut-off
  text.
- **How we judged differences:** we used a bootstrap. We resampled the test set
  10,000 times and recalculated each difference, which gives a 95% range of
  likely values. Near-copies were resampled together so they weren't counted
  as independent examples.
- **Decision rule (decided before testing):** We set the margin at 0.02 before
  testing, about three times how much the fine-tuned model's score varied
  between training runs on validation (standard deviation 0.0066; scores
  0.847 to 0.859). This bases the margin on statistical noise: a gap smaller
  than 0.02 is about what you'd get just by retraining the same model with a
  different random seed, so it isn't a real difference. It is not based on how
  big a gap would matter to someone using the classifier. The main conclusion
  doesn't depend on this choice, because QLoRA's lead (0.20 or more) is far
  larger than any reasonable margin.
  - **Comparable:** the whole 95% range of the difference is within ±0.02.
  - **Better or worse:** the range doesn't include zero.
  - **Inconclusive:** anything else.
- **Checks:** all 17 runs finished on all 1,857 examples, nothing was run
  twice, and the job logs show no errors.

## Results

### Scores for each approach

| Approach | Macro-F1 | 95% range | Accuracy | Harmful F1 | Harmless F1 | Antibias F1 |
|---|---:|---|---:|---:|---:|---:|
| 3B zero-shot | 0.586 | 0.564–0.609 | 0.585 | 0.637 | 0.521 | 0.602 |
| 3B few-shot (average of 6 orders) | 0.602 | 0.581–0.622 | 0.610 | 0.712 | 0.509 | 0.584 |
| **3B QLoRA (average of 3 runs)** | **0.851** | **0.835–0.866** | **0.852** | **0.869** | **0.821** | **0.863** |
| 7B zero-shot | 0.649 | 0.626–0.671 | 0.665 | 0.771 | 0.627 | 0.548 |
| 7B few-shot (average of 6 orders) | 0.610 | 0.590–0.630 | 0.634 | 0.756 | 0.482 | 0.593 |

The three QLoRA runs scored 0.847, 0.851 and 0.855. The few-shot orders ranged
from 0.580 to 0.616 for 3B and from 0.592 to 0.625 for 7B, so the order of the
examples matters a little.

### Main comparisons (planned in advance)

| Comparison | Difference | 95% range | Verdict |
|---|---:|---|---|
| 3B QLoRA vs 3B zero-shot | +0.265 | +0.241 to +0.289 | better |
| 3B QLoRA vs 3B few-shot | +0.249 | +0.227 to +0.271 | better |
| 3B QLoRA vs 7B zero-shot | +0.202 | +0.178 to +0.226 | better |
| 3B QLoRA vs 7B few-shot | +0.241 | +0.219 to +0.262 | better |

### Other comparisons

| Comparison | Difference | 95% range | Verdict |
|---|---:|---|---|
| 7B zero-shot vs 3B zero-shot | +0.062 | +0.039 to +0.086 | better |
| 7B few-shot vs 3B few-shot | +0.009 | −0.009 to +0.026 | inconclusive |
| 3B few-shot vs 3B zero-shot | +0.015 | −0.003 to +0.033 | inconclusive |
| 7B few-shot vs 7B zero-shot | −0.038 | −0.058 to −0.019 | worse |

The larger model beats the smaller one only when neither gets examples. Adding
three examples doesn't clearly help the 3B model, and it makes the 7B model
worse, mostly because the 7B model gets worse at spotting harmless text
(harmless F1 drops from 0.627 to 0.482).

### Validation vs test

| Approach | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| 3B zero-shot | 0.571 | 0.586 |
| 3B few-shot | 0.598 | 0.602 |
| 3B QLoRA | 0.851 | 0.851 |
| 7B zero-shot | 0.637 | 0.649 |
| 7B few-shot | 0.603 | 0.610 |

Every approach scored within 0.015 of its validation score, and the order from
best to worst is the same. The validation results were a reliable preview.

### Where the models go wrong

- **Fine-tuned 3B model:** its mistakes are spread fairly evenly across the
  three labels. The most common one is calling harmless text harmful (about
  73 of 585 harmless excerpts per run).
- **7B zero-shot model:** it struggles most with antibias text. It called 197
  of the 504 antibias excerpts harmless, so it only caught about half of them.

### Real vs generated excerpts

Some BRIDGE excerpts were written by a model rather than taken from real
sources. We checked the results with and without them.

| Subset | Excerpts | 3B QLoRA | 7B zero-shot | 3B zero-shot |
|---|---|---:|---:|---:|
| Real excerpts only (macro-F1) | 1,716 | 0.844 | 0.637 | 0.573 |
| Generated excerpts only (accuracy) | 141 | 0.894 | 0.589 | 0.709 |

With only the real excerpts, all four main comparisons still come out
"better" for QLoRA. For example, it beats 7B zero-shot by 0.207 (range +0.181
to +0.233).

All 141 generated test excerpts have the same label (antibias). Macro-F1
averages over the three labels, and the two missing labels count as zero, so
macro-F1 on this subset can never go above 0.33. We report accuracy for it
instead and ignore its macro-F1 comparisons.

### Results by source

| Source | Excerpts | QLoRA accuracy | 7B zero-shot accuracy |
|---|---:|---:|---:|
| Pile of Law | 752 | 0.779 | 0.548 |
| Social Bias Frames | 508 | 0.884 | 0.882 |
| On the Books: Jim Crow Laws | 222 | 0.877 | 0.595 |
| Mapping Inequality: Redlining | 140 | 0.945 | 0.636 |
| GovReport Summarization | 118 | 0.898 | 0.542 |
| Comparative Agendas Project | 93 | 0.989 | 0.753 |
| LSC Eviction Laws | 24 | 0.944 | 0.792 |

- **Where fine-tuning helps:** mostly on legal and government text.
- **Where it doesn't:** on Social Bias Frames (social media posts, mostly
  harmful), the 7B model does just as well.
- **Hardest source:** Pile of Law, for every approach.

One caution: some sources lean heavily toward one label. Every Comparative
Agendas Project excerpt in the test set is antibias, and 92% of GovReport
excerpts are harmless. So part of the fine-tuned model's advantage may come
from learning which source tends to get which label, not just from
understanding the text.

## Speed and memory

| Approach | Time per example | GPU memory |
|---|---:|---:|
| 3B zero-shot | 0.28 s | 2.9 GiB |
| 3B QLoRA | 0.36 s | 3.0–3.2 GiB |
| 7B zero-shot | 0.17 s | 6.7 GiB |

- **Training:** each QLoRA run took 5.3–5.7 hours. With the newer, faster
  batch setting it takes about 1.8 hours. Prompting needs no training.
- **Memory:** the 3B model needs less than half the memory of the 7B model.
- **Speed:** surprisingly, the 7B model was faster per example, both here and
  on validation. Likely reasons:
  - The 3B model has more layers than the 7B model (36 vs 28). When examples
    are scored one at a time, the number of layers matters more than model
    size.
  - The fine-tuning add-on (the LoRA adapter) was kept separate from the
    model, which adds a little time.

  Merging the adapter into the model or scoring several examples at once
  would change these numbers. The two test jobs also shared a machine, and
  some speeds shifted during the run, so treat the times as rough.

## Limitations

- **What the scores mean:** they show how well each model matches BRIDGE's
  labels. They don't measure fairness in general.
- **Overlap between splits:** we only removed near-copies based on matching
  words. Reworded versions of the same text, or different excerpts from the
  same document, could still appear in both training and test.
- **Source and label:** as noted above, some sources lean toward one label.
- **Prompting setup:** we tested one prompt and one set of three examples. A
  different prompt or different examples might do better. We designed the
  prompt using validation data only.
- **Small setup difference:** the QLoRA models were trained with one GPU
  setting (cuDNN attention) turned on, and the test ran with it off. This
  doesn't affect the scores when examples are scored one at a time.
- **The test set is now used:** if we change the models and test again, the
  new results won't be a fair, unseen test.

## Files

- **Predictions and scores for each approach:**
  - `results/bridge_test_final/small_20261130T040410432798Z/`
  - `results/bridge_test_final/large_20261130T040409959080Z/`
- **Bootstrap results:** `results/bridge_test_final/analysis/`
- **Analysis script:** `experiments/final_test/analyze_test.py`. It reruns in a
  few seconds:
  `.venv/bin/python -I experiments/final_test/analyze_test.py`

## AI tools used

This project used Claude Opus 5.5 (medium effort) and Codex GPT-6 Astra (light
effort).
