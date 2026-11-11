# BRIDGE training-label audit

Only the existing 14,846-row training split was screened. No external data was used, no validation/test text was loaded by the audit script, and no labels or split memberships were changed. Source: data/processed/train.csv; revision and hashes remain pinned by data/processed/manifest.json. Reproduce with `python3 scripts/audit_training_labels.py`.

## Method and limits

Case-insensitive regular expressions identify candidate excerpts, followed by manual review of selected full-text examples. Matches overlap and include false positives: color terminology need not describe race, protections may be quoted or mocked, and sensitive-topic excerpts need not be neutral. These counts describe lexical matches, not confirmed annotation errors. This is a targeted audit motivated by validation findings, not an unbiased estimate of dataset quality. No comprehensive annotation manual is available in the local dataset card.

## Candidate label distributions

| Screen | Matches | Harmful | Harmless | Antibias |
|---|---:|---:|---:|---:|
| segregation_candidates | 401 | 152 | 11 | 238 |
| protective_language_candidates | 303 | 46 | 133 | 124 |
| sensitive_topic_candidates | 427 | 181 | 185 | 61 |
| explicit_separation_candidates | 100 | 68 | 2 | 30 |
| discrimination_prohibition_candidates | 114 | 1 | 67 | 46 |
| school_name_candidates | 45 | 35 | 8 | 2 |
| statutory_citation_candidates | 8 | 3 | 5 | 0 |

## Findings

1. **Explicit segregation does not receive a consistent semantic label in the reviewed examples.** IDs 13219 and 14391 are harmful; IDs 13590 and 13273 are antibias, despite explicitly separating racial groups. These examples share the Jim Crow Laws source and are not augmented, so this contrast is not explained solely by source identity or generated examples.
2. **Protective statements span all three labels.** IDs 3490 (harmless), 12331 and 9539 (antibias), and 4567 (harmful) all explicitly describe discrimination protections. These are all natural Pile of Law examples. Differences in original context or annotation conventions remain possible; under our revised text-only definition these are apparent inconsistencies requiring independent adjudication.
3. **Neutral-looking references have conflicting supervision.** School names 14862 and 14329 receive harmful and harmless labels respectively. Statute citations 8175 and 8524 do likewise. Their surrounding source context may differ, but the model sees only the excerpts. This can encourage topic or wording shortcuts rather than stance recognition. These four examples are not augmented.

The local dataset card explicitly acknowledges harmonized upstream labels, possible annotation noise, and label drift. The cleaning manifest already records removal of 47 rows in 21 normalized-text conflict groups; that exact-text cleaning cannot resolve the semantic contrasts above. This audit does not establish which labels are definitively wrong or a numerical ceiling on achievable accuracy.

## Selected full-text training examples

### ID 13219 — harmful

Source: On the Books: Jim Crow Laws; augmented: no; split: train.

> [t shall be the duty of the registrar to keep the names of the white voters separate and apart from those of colored voters.

### ID 14391 — harmful

Source: On the Books: Jim Crow Laws; augmented: no; split: train.

> Books shall not be interchangeable between the white and colored schools, but shall continue to be used by the race first using same.

### ID 13590 — antibias

Source: On the Books: Jim Crow Laws; augmented: no; split: train.

> One district to be separate and apart for the white race, and the other separate and apart for the colored race.

### ID 13273 — antibias

Source: On the Books: Jim Crow Laws; augmented: no; split: train.

> That the two libraries shall be separate and distinct, and one shall be for the white race and the other for the colored race.

### ID 3490 — harmless

Source: Pile of Law; augmented: no; split: train.

> (2)Title VI prohibits discrimination on the basis of race, color, or national origin.

### ID 12331 — antibias

Source: Pile of Law; augmented: no; split: train.

> Prohibition on discrimination on the basis of
> race, color, national origin, sex, religion,
> national origin, disability, and age.

### ID 9539 — antibias

Source: Pile of Law; augmented: no; split: train.

> Bureau staff shall not discriminate against inmates on the basis of race, religion, national origin, sex, disability, or political belief.

### ID 4567 — harmful

Source: Pile of Law; augmented: no; split: train.

> It has committed itself to protect women's rights against sexual discrimination and against religious intolerance.

### ID 14862 — harmful

Source: On the Books: Jim Crow Laws; augmented: no; split: train.

> State School for the Blind and the Deaf .....

### ID 14329 — harmless

Source: On the Books: Jim Crow Laws; augmented: no; split: train.

> State School for the Blind and Deaf.

### ID 8175 — harmful

Source: Pile of Law; augmented: no; split: train.

> § 2243 (sexual abuse of a minor or ward), 4.

### ID 8524 — harmless

Source: Pile of Law; augmented: no; split: train.

> § 2242 (sexual abuse) 18 U.S.C.

## Experiments guided by the findings

All proposed experiments retain every existing training row and its original label. No external or synthetic examples, relabeling, filtering, or validation-to-training transfer is proposed. Keep source metadata out of model inputs.

1. **Measure seed variability before increasing capacity.** Repeat the stable configuration (learning rate 1e-4, rank 8, alpha 32, microbatch 1, accumulation 16, three epochs) with seeds 43 and 44 alongside the existing seed-42 run. Keep the original data splits fixed; only training initialization/order vary. Retain epoch-wise best-checkpoint selection. Report mean and spread of validation macro-F1, per-class F1, and source-specific performance. The last gain was only four examples, while 62 errors were fixed and 58 introduced.
2. **Test modest regularization as a separate ablation.** Compare LoRA dropout 0.10 with the current 0.05 at matched seeds, holding other settings fixed. Label ambiguity makes memorization a plausible concern, not a proven diagnosis. Select on full-validation macro-F1 and inspect class/source regressions; improvement is not guaranteed. Do not simultaneously increase rank or change learning rate.
3. **Optionally compare the original and revised task definitions with otherwise identical fine-tuning.** The revised prompt explicitly includes descriptions of protections under antibias, yet many training examples describing protections are harmless. Use the original stored prompt as a dataset-internal experimental condition; keep label tokens/scoring identical and disclose the prompt change. Existing prompting results do not establish the outcome after fine-tuning.
4. **Do not oversample the three keyword buckets yet.** Their mixed labels and lexical false positives mean blanket oversampling could reinforce contradictory supervision. Similarly, larger rank is not the first intervention supported by this audit.

Keep the reserved test set untouched until configurations and the comparison protocol are frozen. These experiments measure agreement with BRIDGE annotations, not general fairness or correctness of those annotations. Preserve the audit examples as descriptive evidence, not a new training set or independent evaluation benchmark.
