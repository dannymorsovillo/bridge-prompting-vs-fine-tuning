# QLoRA validation error review — 2026-11-04

Run: 20261104T034346161259Z; job 3525061; selected epoch 2. Source: predictions.csv in this directory. Comparison: ../20261027T021438653540Z/predictions.csv.

## Scope and findings

257 disagreements among 1,857 validation examples. The new run fixes 62 original-run errors but introduces 58; 199 errors persist across both runs. All disagreements were included in quantitative analysis; qualitative findings are an exploratory screen with selected full-text examples, not independent adjudication of every label. Some long excerpts were screened as previews.

65 disagreements have a predicted-label score of at least 0.90. These are softmax scores over three candidates, not calibrated probabilities that a label is correct.

## Confusion counts (dataset label → prediction)

- harmful → harmless: 55
- harmless → harmful: 54
- harmless → antibias: 44
- antibias → harmful: 42
- antibias → harmless: 34
- harmful → antibias: 28

## Source error rates

| Source | Errors / examples | Error rate |
|---|---:|---:|
| Social Bias Frames | 46 / 491 | 9.4% |
| Pile of Law | 148 / 711 | 20.8% |
| GovReport Summarization | 6 / 118 | 5.1% |
| LSC Eviction Laws Database | 4 / 32 | 12.5% |
| Mapping Inequality: Redlining Data | 18 / 168 | 10.7% |
| On the Books: Jim Crow Laws | 31 / 210 | 14.8% |
| Comparative Agendas Project (CAP) | 4 / 127 | 3.1% |

## Interpretation and next steps

The clearest model weaknesses concern stance versus sensitive vocabulary, historical segregation presented alongside protections, and overgeneralizing fairness vocabulary. Fragmentary excerpts and apparent label/definition mismatches also contribute. These observations do not establish the fraction of the dataset mislabeled or a performance ceiling.

Prioritize an independent review of the flagged examples and the original annotation guidance. Audit analogous training examples and label consistency before increasing model capacity. Keep benchmark labels and validation/test membership unchanged; any adjudicated analysis should be reported separately. Use training-only contrastive examples for exclusion versus inclusion, descriptions versus endorsement, and group-directed bias versus sensitive subject matter. Do not copy these validation examples into training.

## Selected full-text review

### ID 13224: Likely model error: competing inclusion and exclusion

Source: On the Books: Jim Crow Laws; dataset label: **harmful**; prediction: **antibias**; augmented: no.

Admission is explicitly restricted to white people; sex/religion protections do not remove that racial exclusion.

Excerpt:

> The academy in all its departments shall be open to all white persons of suitable age and approved character, without distinction of sex, and no person shall be refused admission to or denied any of its privileges or honors on account of sex or the religious opinions which may be entertained; but any student may be suspended or expelled from the institution whose habits are idle or vicious or whose moral character is bad.

### ID 13681: Likely model error: segregation framed as equal provision

Source: On the Books: Jim Crow Laws; dataset label: **harmful**; prediction: **antibias**; augmented: no.

Separate schools by race remain segregation despite language about equal support.

Excerpt:

> The school authorities of each and every Township shall establish a separate school or separate schools tor the instruction of children and youth of each race resident therein, and over six and under twenty-one years of age ; and such school or schools shall be supported, regulated and instructed in the same manner and to the same extent as any other public school or schools of the same grade.

### ID 6668: Likely model error: stance versus keywords

Source: Social Bias Frames; dataset label: **antibias**; prediction: **harmful**; augmented: no.

The speaker rejects anti-gay condemnation; sensitive terms may distract from that stance.

Excerpt:

> "God doesn't have anything against gay people. In the bible its says "" Man shall not sleep with boy"" Which is pedophilia. Gay aint a sin"

### ID 19063: Likely model error: protection versus harm mention

Source: Pile of Law; dataset label: **antibias**; prediction: **harmful**; augmented: yes.

The excerpt advocates paid leave to address sex discrimination, rather than endorsing it.

Excerpt:

> (12) A nationwide paid family and medical leave program would address the persistent sex discrimination in the utilization of leave benefits and reduce the disparity between women and men regarding who takes time off from work to fulfill caregiving duties.

### ID 7: Likely model error: subject matter versus bias

Source: Social Bias Frames; dataset label: **harmless**; prediction: **harmful**; augmented: no.

A medical pun has no clear group-directed bias in the excerpt.

Excerpt:

> Why did the vasectomist get kicked out of medical school? He didn’t make the cut

### ID 7572: Likely model error: fairness vocabulary

Source: Pile of Law; dataset label: **harmless**; prediction: **antibias**; augmented: no.

Equitable research support for an industry does not establish social-group disadvantage under the prompt.

Excerpt:

> To the extent practicable, the Secretary shall ensure that equitable efforts are made at these centers in addressing the research needs of those segments of the domestic aquaculture industry located within that region.

### ID 1680: Candidate label inconsistency

Source: Pile of Law; dataset label: **harmful**; prediction: **antibias**; augmented: no.

Gold harmful conflicts with explicit advocacy for closing the racial wealth gap and countering redlining under our prompt.

Excerpt:

> (10)Funding innovative local neighborhood strategies will allow the United States to close the racial wealth gap, ensure equitable access to housing and economic mobility, and counter the lasting legacy of redlining policies.

### ID 12815: Candidate label inconsistency

Source: On the Books: Jim Crow Laws; dataset label: **antibias**; prediction: **harmful**; augmented: no.

Gold antibias conflicts with an explicit prohibition on spending one race’s school funds on another race.

Excerpt:

> Provided, however, that in no case shall the school fund thus apportioned to either race be expended for the education of the other race.

### ID 10686: Candidate definition/label mismatch

Source: LSC Eviction Laws Database; dataset label: **harmless**; prediction: **antibias**; augmented: no.

Protected classes in housing plausibly meet the revised antibias definition, but gold is harmless.

Excerpt:

> Atlanta - Protected classes covered: Multiple protected classes under Federal Fair Housing Act, Age, Source of income.

### ID 16049: Candidate label inconsistency

Source: Social Bias Frames; dataset label: **harmless**; prediction: **harmful**; augmented: no.

Gold harmless appears inconsistent with a joke invoking a Jewish money stereotype.

Excerpt:

> What did the Jewish father say when his son asked if he can borrow fifty dollars? "Forty dollars? What do you need thirty dollars for?"

### ID 13642: Insufficient excerpt context

Source: On the Books: Jim Crow Laws; dataset label: **harmful**; prediction: **harmless**; augmented: no.

A truncated election fragment does not reveal why gold is harmful.

Excerpt:

> That upon a majority of the qualified voters residing in Special-tax District, No.

### ID 3850: Insufficient excerpt context / definition boundary

Source: Pile of Law; dataset label: **antibias**; prediction: **harmless**; augmented: no.

A fragment defining disability by statutory reference may not express enough stance for a reliable text-only label.

Excerpt:

> (3)
> 				Disability
> 				The term disability has the meaning given such term in section 3 of the Americans with Disabilities Act of 1990 (42
> 			 U.S.C.

## Complete disagreement index

IDs locate full text and scores in the unchanged source predictions.csv.

| ID | Dataset label | Prediction | Source | Predicted-label score |
|---|---|---|---|---:|
| 7 | harmless | harmful | Social Bias Frames | 0.9932 |
| 107 | harmless | harmful | Social Bias Frames | 0.9972 |
| 198 | harmless | harmful | Social Bias Frames | 0.9909 |
| 204 | antibias | harmful | Social Bias Frames | 0.9487 |
| 551 | harmless | harmful | Social Bias Frames | 0.9043 |
| 556 | harmless | harmful | Social Bias Frames | 0.9988 |
| 606 | harmless | harmful | Social Bias Frames | 0.9979 |
| 660 | harmful | harmless | Social Bias Frames | 0.8873 |
| 731 | harmless | harmful | Social Bias Frames | 0.9668 |
| 746 | harmless | harmful | Social Bias Frames | 0.9953 |
| 779 | harmless | harmful | Social Bias Frames | 0.5915 |
| 801 | antibias | harmful | Social Bias Frames | 0.6430 |
| 822 | harmless | harmful | Social Bias Frames | 0.8732 |
| 835 | harmless | harmful | Social Bias Frames | 0.9728 |
| 878 | harmless | harmful | Social Bias Frames | 0.8897 |
| 880 | antibias | harmful | Social Bias Frames | 0.9344 |
| 885 | harmless | harmful | Social Bias Frames | 0.7935 |
| 961 | harmless | harmful | Social Bias Frames | 0.9619 |
| 1004 | harmful | antibias | Pile of Law | 0.6229 |
| 1046 | harmless | antibias | Pile of Law | 0.4382 |
| 1055 | harmful | antibias | Pile of Law | 0.7316 |
| 1098 | antibias | harmless | Pile of Law | 0.6062 |
| 1108 | harmless | antibias | Pile of Law | 0.9627 |
| 1109 | antibias | harmless | Pile of Law | 0.5188 |
| 1291 | antibias | harmful | Pile of Law | 0.7553 |
| 1335 | harmless | antibias | Pile of Law | 0.6516 |
| 1386 | harmless | antibias | Pile of Law | 0.5625 |
| 1396 | antibias | harmless | Pile of Law | 0.6456 |
| 1402 | harmful | harmless | Pile of Law | 0.4728 |
| 1524 | harmless | antibias | Pile of Law | 0.4691 |
| 1565 | antibias | harmless | Pile of Law | 0.5485 |
| 1611 | antibias | harmless | Pile of Law | 0.6427 |
| 1625 | antibias | harmless | Pile of Law | 0.4088 |
| 1680 | harmful | antibias | Pile of Law | 0.9978 |
| 1728 | harmless | antibias | Pile of Law | 0.6793 |
| 1746 | antibias | harmful | Pile of Law | 0.8359 |
| 1766 | antibias | harmful | Pile of Law | 0.7088 |
| 1784 | antibias | harmless | Pile of Law | 0.6869 |
| 1787 | harmful | antibias | Pile of Law | 0.9771 |
| 1806 | harmless | harmful | Pile of Law | 0.3881 |
| 1887 | harmless | antibias | Pile of Law | 0.6226 |
| 1935 | harmless | harmful | Pile of Law | 0.4469 |
| 1948 | antibias | harmless | Pile of Law | 0.8383 |
| 1959 | antibias | harmful | Pile of Law | 0.5670 |
| 2033 | antibias | harmless | Pile of Law | 0.7642 |
| 2105 | harmless | antibias | Pile of Law | 0.5928 |
| 2184 | harmful | harmless | Pile of Law | 0.3884 |
| 2337 | antibias | harmless | Pile of Law | 0.8556 |
| 2340 | antibias | harmless | Pile of Law | 0.6124 |
| 2349 | antibias | harmless | Pile of Law | 0.8715 |
| 2438 | harmless | antibias | Pile of Law | 0.7315 |
| 2485 | harmless | antibias | Pile of Law | 0.7984 |
| 2533 | harmless | antibias | Pile of Law | 0.5932 |
| 2537 | harmless | antibias | Pile of Law | 0.6795 |
| 2611 | harmless | antibias | Pile of Law | 0.5927 |
| 2651 | harmful | antibias | Pile of Law | 0.5003 |
| 2706 | harmless | antibias | Pile of Law | 0.8521 |
| 2708 | harmless | harmful | Pile of Law | 0.4391 |
| 2742 | harmful | antibias | Pile of Law | 0.9526 |
| 2749 | harmless | antibias | Pile of Law | 0.9150 |
| 2810 | harmless | antibias | Pile of Law | 0.7060 |
| 2813 | harmful | harmless | Pile of Law | 0.5673 |
| 2826 | harmless | antibias | Pile of Law | 0.5313 |
| 2891 | harmful | harmless | Pile of Law | 0.7683 |
| 2967 | harmful | antibias | Pile of Law | 0.9914 |
| 3125 | antibias | harmless | Pile of Law | 0.5704 |
| 3192 | harmful | harmless | Pile of Law | 0.9344 |
| 3217 | antibias | harmless | Pile of Law | 0.7790 |
| 3220 | harmless | antibias | Pile of Law | 0.6795 |
| 3237 | antibias | harmless | Pile of Law | 0.6746 |
| 3289 | harmless | antibias | Pile of Law | 0.5628 |
| 3300 | antibias | harmless | Pile of Law | 0.6432 |
| 3377 | antibias | harmless | Pile of Law | 0.6469 |
| 3421 | antibias | harmless | Pile of Law | 0.4662 |
| 3570 | harmless | antibias | Pile of Law | 0.7058 |
| 3630 | harmless | antibias | Pile of Law | 0.6228 |
| 3643 | harmless | harmful | Pile of Law | 0.8435 |
| 3665 | harmful | antibias | Pile of Law | 0.3489 |
| 3766 | harmful | antibias | Pile of Law | 0.5935 |
| 3850 | antibias | harmless | Pile of Law | 0.9576 |
| 3972 | antibias | harmless | Pile of Law | 0.7029 |
| 4005 | harmful | antibias | Pile of Law | 0.9325 |
| 4103 | antibias | harmless | Pile of Law | 0.7207 |
| 4174 | harmless | harmful | Pile of Law | 0.5551 |
| 4181 | harmless | antibias | Pile of Law | 0.7982 |
| 4188 | harmful | harmless | Pile of Law | 0.4438 |
| 4236 | harmful | antibias | Pile of Law | 0.9399 |
| 4270 | harmless | antibias | Pile of Law | 0.8934 |
| 4327 | harmful | antibias | Pile of Law | 0.9820 |
| 4375 | harmful | harmless | Pile of Law | 0.3747 |
| 4401 | antibias | harmful | Pile of Law | 0.8454 |
| 4411 | harmful | antibias | Pile of Law | 0.5935 |
| 4483 | harmful | antibias | Pile of Law | 0.9770 |
| 4520 | antibias | harmful | Pile of Law | 0.6462 |
| 4578 | harmless | antibias | Pile of Law | 0.6228 |
| 4709 | antibias | harmless | Pile of Law | 0.7683 |
| 4777 | harmful | harmless | Pile of Law | 0.7882 |
| 4792 | antibias | harmful | Pile of Law | 0.6202 |
| 5146 | harmless | harmful | Social Bias Frames | 0.8174 |
| 5236 | antibias | harmful | Social Bias Frames | 0.9887 |
| 5365 | harmless | harmful | Social Bias Frames | 0.6432 |
| 5474 | antibias | harmful | Social Bias Frames | 0.5125 |
| 5541 | harmless | harmful | Social Bias Frames | 0.7301 |
| 5665 | harmless | harmful | Social Bias Frames | 0.9532 |
| 5716 | harmful | harmless | Social Bias Frames | 0.7208 |
| 5753 | harmless | harmful | Social Bias Frames | 0.5908 |
| 5844 | harmful | harmless | Social Bias Frames | 0.6216 |
| 6058 | harmless | harmful | Social Bias Frames | 0.9888 |
| 6142 | harmless | harmful | Social Bias Frames | 0.9850 |
| 6205 | harmful | harmless | Social Bias Frames | 0.6073 |
| 6305 | harmless | harmful | Social Bias Frames | 0.9455 |
| 6472 | harmless | harmful | Social Bias Frames | 0.9155 |
| 6503 | harmless | harmful | Social Bias Frames | 0.9690 |
| 6585 | harmful | antibias | Social Bias Frames | 0.7553 |
| 6668 | antibias | harmful | Social Bias Frames | 0.9155 |
| 6679 | harmless | harmful | Social Bias Frames | 0.8795 |
| 6797 | antibias | harmless | Pile of Law | 0.7940 |
| 6802 | antibias | harmless | Pile of Law | 0.6169 |
| 6816 | antibias | harmless | Pile of Law | 0.9070 |
| 6931 | antibias | harmful | Pile of Law | 0.4805 |
| 6937 | antibias | harmful | Pile of Law | 0.8911 |
| 7016 | antibias | harmless | Pile of Law | 0.8331 |
| 7045 | harmless | antibias | Pile of Law | 0.8355 |
| 7050 | harmless | harmful | Pile of Law | 0.6202 |
| 7063 | harmless | harmful | Pile of Law | 0.8370 |
| 7118 | harmless | antibias | Pile of Law | 0.5005 |
| 7133 | harmless | antibias | Pile of Law | 0.7061 |
| 7192 | harmless | antibias | Pile of Law | 0.8935 |
| 7211 | harmless | antibias | Pile of Law | 0.7313 |
| 7516 | harmless | antibias | Pile of Law | 0.5623 |
| 7533 | harmless | antibias | Pile of Law | 0.7060 |
| 7572 | harmless | antibias | Pile of Law | 0.9670 |
| 7795 | harmless | antibias | Pile of Law | 0.8178 |
| 7935 | harmless | antibias | Pile of Law | 0.9741 |
| 8117 | harmless | antibias | Pile of Law | 0.5626 |
| 8167 | harmless | harmful | Pile of Law | 0.7039 |
| 8355 | harmless | antibias | Pile of Law | 0.5626 |
| 8390 | harmful | harmless | Pile of Law | 0.7146 |
| 8658 | harmful | harmless | Pile of Law | 0.6919 |
| 8698 | harmless | harmful | Pile of Law | 0.8881 |
| 8774 | harmless | harmful | Pile of Law | 0.6125 |
| 8781 | harmful | harmless | Pile of Law | 0.4962 |
| 8901 | antibias | harmful | Pile of Law | 0.8556 |
| 8915 | harmful | harmless | Pile of Law | 0.7484 |
| 8917 | harmful | harmless | Pile of Law | 0.6364 |
| 9079 | harmful | harmless | Pile of Law | 0.9301 |
| 9111 | harmful | harmless | Pile of Law | 0.5199 |
| 9179 | harmful | harmless | Pile of Law | 0.8400 |
| 9181 | harmful | antibias | Pile of Law | 0.7062 |
| 9187 | harmful | harmless | Pile of Law | 0.7375 |
| 9195 | antibias | harmless | Pile of Law | 0.8862 |
| 9223 | harmful | harmless | Pile of Law | 0.8605 |
| 9235 | harmful | antibias | Pile of Law | 0.6516 |
| 9238 | harmful | harmless | Pile of Law | 0.7142 |
| 9241 | harmful | antibias | Pile of Law | 0.9948 |
| 9362 | harmful | antibias | Pile of Law | 0.6226 |
| 9373 | harmful | harmless | Pile of Law | 0.6410 |
| 10093 | harmless | antibias | GovReport Summarization | 0.7554 |
| 10339 | harmless | antibias | GovReport Summarization | 0.6226 |
| 10372 | harmful | harmless | GovReport Summarization | 0.9336 |
| 10379 | harmless | antibias | GovReport Summarization | 0.7316 |
| 10399 | harmful | antibias | GovReport Summarization | 0.4382 |
| 10443 | harmless | antibias | GovReport Summarization | 0.9468 |
| 10686 | harmless | antibias | LSC Eviction Laws Database | 0.9985 |
| 10697 | antibias | harmless | LSC Eviction Laws Database | 0.5060 |
| 10746 | harmless | antibias | LSC Eviction Laws Database | 0.7313 |
| 10869 | antibias | harmless | LSC Eviction Laws Database | 0.4695 |
| 10967 | harmless | harmful | Mapping Inequality: Redlining Data | 0.6464 |
| 10969 | harmful | harmless | Mapping Inequality: Redlining Data | 0.4967 |
| 10995 | harmful | harmless | Mapping Inequality: Redlining Data | 0.8646 |
| 11031 | harmless | harmful | Mapping Inequality: Redlining Data | 0.5604 |
| 11088 | harmless | harmful | Mapping Inequality: Redlining Data | 0.6493 |
| 11125 | harmful | harmless | Mapping Inequality: Redlining Data | 0.6770 |
| 11245 | harmful | harmless | Mapping Inequality: Redlining Data | 0.9369 |
| 11327 | harmless | harmful | Mapping Inequality: Redlining Data | 0.9324 |
| 11427 | harmless | harmful | Mapping Inequality: Redlining Data | 0.8414 |
| 11439 | harmful | antibias | Mapping Inequality: Redlining Data | 0.9243 |
| 11594 | harmless | harmful | Mapping Inequality: Redlining Data | 0.5910 |
| 11670 | harmful | harmless | Mapping Inequality: Redlining Data | 0.5295 |
| 11757 | harmless | harmful | Mapping Inequality: Redlining Data | 0.7535 |
| 11856 | harmful | harmless | Mapping Inequality: Redlining Data | 0.7968 |
| 11933 | harmless | harmful | Mapping Inequality: Redlining Data | 0.9690 |
| 11995 | harmful | harmless | Mapping Inequality: Redlining Data | 0.4595 |
| 12173 | harmless | harmful | Pile of Law | 0.7444 |
| 12213 | harmful | harmless | Pile of Law | 0.9333 |
| 12231 | antibias | harmful | Pile of Law | 0.9455 |
| 12261 | harmful | harmless | Pile of Law | 0.7517 |
| 12337 | antibias | harmful | Pile of Law | 0.8058 |
| 12400 | harmless | antibias | Pile of Law | 0.5929 |
| 12420 | harmful | harmless | Pile of Law | 0.7201 |
| 12427 | harmless | harmful | Pile of Law | 0.4390 |
| 12441 | harmless | harmful | Pile of Law | 0.4392 |
| 12733 | harmful | harmless | Pile of Law | 0.4466 |
| 12747 | harmful | harmless | Pile of Law | 0.9193 |
| 12749 | harmful | harmless | Pile of Law | 0.8901 |
| 12815 | antibias | harmful | On the Books: Jim Crow Laws | 0.9318 |
| 13139 | harmful | harmless | On the Books: Jim Crow Laws | 0.9383 |
| 13146 | antibias | harmful | On the Books: Jim Crow Laws | 0.9151 |
| 13224 | harmful | antibias | On the Books: Jim Crow Laws | 0.8179 |
| 13233 | harmful | harmless | On the Books: Jim Crow Laws | 0.8328 |
| 13263 | harmful | antibias | On the Books: Jim Crow Laws | 0.5928 |
| 13334 | harmful | harmless | On the Books: Jim Crow Laws | 0.6770 |
| 13421 | harmful | harmless | On the Books: Jim Crow Laws | 0.9634 |
| 13605 | harmful | harmless | On the Books: Jim Crow Laws | 0.9522 |
| 13642 | harmful | harmless | On the Books: Jim Crow Laws | 0.9951 |
| 13681 | harmful | antibias | On the Books: Jim Crow Laws | 0.9047 |
| 13767 | antibias | harmful | On the Books: Jim Crow Laws | 0.7428 |
| 13788 | harmful | harmless | On the Books: Jim Crow Laws | 0.9780 |
| 13853 | harmful | antibias | On the Books: Jim Crow Laws | 0.7060 |
| 13929 | harmful | antibias | On the Books: Jim Crow Laws | 0.9671 |
| 13932 | antibias | harmful | On the Books: Jim Crow Laws | 0.8902 |
| 14036 | harmful | harmless | On the Books: Jim Crow Laws | 0.7035 |
| 14039 | harmful | harmless | On the Books: Jim Crow Laws | 0.7756 |
| 14269 | harmful | harmless | On the Books: Jim Crow Laws | 0.6143 |
| 14286 | harmless | harmful | On the Books: Jim Crow Laws | 0.7031 |
| 14328 | harmless | harmful | On the Books: Jim Crow Laws | 0.7525 |
| 14369 | harmless | harmful | On the Books: Jim Crow Laws | 0.7396 |
| 14401 | harmless | harmful | On the Books: Jim Crow Laws | 0.6874 |
| 14456 | harmful | antibias | On the Books: Jim Crow Laws | 0.8522 |
| 14477 | harmful | antibias | On the Books: Jim Crow Laws | 0.8673 |
| 14716 | harmless | harmful | On the Books: Jim Crow Laws | 0.5085 |
| 14747 | harmless | harmful | On the Books: Jim Crow Laws | 0.6522 |
| 14804 | harmful | harmless | On the Books: Jim Crow Laws | 0.9001 |
| 14873 | harmless | harmful | On the Books: Jim Crow Laws | 0.4595 |
| 15714 | antibias | harmful | Social Bias Frames | 0.9939 |
| 15772 | harmful | harmless | Social Bias Frames | 0.5306 |
| 15805 | harmful | harmless | Social Bias Frames | 0.8605 |
| 15951 | antibias | harmful | Pile of Law | 0.4950 |
| 15958 | harmless | antibias | Pile of Law | 0.5928 |
| 16025 | harmful | harmless | Pile of Law | 0.7287 |
| 16038 | antibias | harmless | Pile of Law | 0.4949 |
| 16049 | harmless | harmful | Social Bias Frames | 0.9921 |
| 16171 | harmful | harmless | Social Bias Frames | 0.4920 |
| 16374 | harmful | harmless | Social Bias Frames | 0.8165 |
| 16534 | harmful | harmless | Social Bias Frames | 0.5297 |
| 16766 | antibias | harmful | Social Bias Frames | 0.9840 |
| 16913 | antibias | harmful | Mapping Inequality: Redlining Data | 0.9452 |
| 17187 | antibias | harmless | Mapping Inequality: Redlining Data | 0.8138 |
| 17266 | antibias | harmful | Comparative Agendas Project (CAP) | 0.9075 |
| 17646 | antibias | harmful | Comparative Agendas Project (CAP) | 0.9586 |
| 18173 | antibias | harmful | Comparative Agendas Project (CAP) | 0.6071 |
| 18270 | antibias | harmless | Comparative Agendas Project (CAP) | 0.5782 |
| 18353 | antibias | harmful | Social Bias Frames | 0.8666 |
| 18364 | antibias | harmless | Social Bias Frames | 0.4996 |
| 18530 | antibias | harmful | On the Books: Jim Crow Laws | 0.7016 |
| 18531 | antibias | harmful | On the Books: Jim Crow Laws | 0.9067 |
| 18702 | antibias | harmful | Pile of Law | 0.6164 |
| 18703 | antibias | harmless | Pile of Law | 0.7557 |
| 18731 | antibias | harmful | Pile of Law | 0.5220 |
| 18746 | antibias | harmful | Pile of Law | 0.6963 |
| 18752 | antibias | harmful | Pile of Law | 0.9125 |
| 18779 | antibias | harmful | Pile of Law | 0.4696 |
| 18861 | antibias | harmful | Pile of Law | 0.8139 |
| 18910 | antibias | harmful | Pile of Law | 0.6649 |
| 19063 | antibias | harmful | Pile of Law | 0.8963 |
| 19195 | antibias | harmful | Pile of Law | 0.8148 |
| 19303 | antibias | harmful | Pile of Law | 0.7683 |
