# Full 7B validation evaluation

Job 3590314; run 20261113T035610187727Z. Seven complete conditions, 1,857 validation examples each. All prediction IDs and gold labels match validation. Recomputed accuracy, macro-F1 and per-class metrics match saved results. Prompt, validation hash, precision, candidate tokens and score rule match the corresponding revised 3B runs. All six demonstration orders match seed 45.

        condition  accuracy  macro_f1  serial_examples_per_second  peak_allocated_gib
        zero_shot  0.658051  0.636697                    6.143246            5.432323
few_shot_order_01  0.639203  0.612824                    6.123698            5.450119
few_shot_order_02  0.623048  0.610844                    6.251714            5.450119
few_shot_order_03  0.613355  0.584415                    6.220521            5.450119
few_shot_order_04  0.639203  0.619730                    6.219356            5.450119
few_shot_order_05  0.612278  0.592162                    6.424023            5.450119
few_shot_order_06  0.623586  0.597934                    6.535050            5.450119

Few-shot averages: {'accuracy': 0.6251121881170346, 'macro_f1': 0.6029847927308257}
Across-order sample standard deviations: {'accuracy': 0.011888197390367217, 'macro_f1': 0.013612139832978572}

Mean few-shot per-class metrics:
          precision    recall        f1  support
label                                           
antibias   0.474186  0.672288  0.555445    504.0
harmful    0.768727  0.762153  0.764458    768.0
harmless   0.629065  0.404558  0.489052    585.0

Summed condition evaluation wall time: 34.74 minutes (excludes model loading and prompt preparation).

7B zero-shot is the strongest 7B condition on validation. Few-shot increases antibias recall but reduces harmless recall and antibias precision. The existing 3B QLoRA runs substantially outperform all 7B prompting conditions. These are validation comparisons, not test results or causal isolation of parameter count.
