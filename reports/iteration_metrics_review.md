# BRIDGE iteration metric review

All full runs use the same 1,857 validation examples: 768 harmful, 585 harmless, 504 antibias. All values below are percentages. P = precision; R = recall. These are validation results, not test-set results. Few-shot summary metrics are arithmetic means across six orders. F1 is averaged after calculation, not calculated from averaged precision and recall.

Precision measures how often a predicted label is correct. Recall measures how many actual examples of a label were found. F1 balances the two. Macro-F1 averages the three class F1 scores equally.

## baseline 20261007

Source: `results/bridge_baseline/20261007T175923324103Z`. Mean accuracy: 58.48%; macro-F1: 54.49%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 77.76 | 62.37 | 69.22 |
| harmless | 45.56 | 83.42 | 58.94 |
| antibias | 70.00 | 23.61 | 35.31 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 58.48 | 54.49 | 77.76/62.37/69.22 | 45.56/83.42/58.94 | 70.00/23.61/35.31 |

## baseline 20261013

Source: `results/bridge_baseline/20261013T010641912752Z`. Mean accuracy: 58.48%; macro-F1: 54.49%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 77.76 | 62.37 | 69.22 |
| harmless | 45.56 | 83.42 | 58.94 |
| antibias | 70.00 | 23.61 | 35.31 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 58.48 | 54.49 | 77.76/62.37/69.22 | 45.56/83.42/58.94 | 70.00/23.61/35.31 |

## baseline 20261014

Source: `results/bridge_baseline/20261014T013101086360Z`. Mean accuracy: 58.48%; macro-F1: 54.49%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 77.76 | 62.37 | 69.22 |
| harmless | 45.56 | 83.42 | 58.94 |
| antibias | 70.00 | 23.61 | 35.31 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 58.48 | 54.49 | 77.76/62.37/69.22 | 45.56/83.42/58.94 | 70.00/23.61/35.31 |

## baseline 20261014

Source: `results/bridge_baseline/20261014T023121617387Z`. Mean accuracy: 58.48%; macro-F1: 54.49%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 77.76 | 62.37 | 69.22 |
| harmless | 45.56 | 83.42 | 58.94 |
| antibias | 70.00 | 23.61 | 35.31 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 58.48 | 54.49 | 77.76/62.37/69.22 | 45.56/83.42/58.94 | 70.00/23.61/35.31 |

## few_shot 20261007 demonstration seed 42

Source: `results/bridge_few_shot/20261007T180635908541Z`. Mean accuracy: 57.57%; macro-F1: 51.16%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 84.42 | 59.79 | 69.77 |
| harmless | 44.24 | 91.51 | 59.63 |
| antibias | 73.40 | 14.78 | 24.09 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| order_01 | 57.89 | 48.93 | 84.82/65.49/73.92 | 44.18/91.45/59.58 | 69.81/7.34/13.29 |
| order_02 | 58.75 | 51.80 | 83.08/64.58/72.67 | 45.24/90.26/60.27 | 72.04/13.29/22.45 |
| order_03 | 57.08 | 49.52 | 84.23/61.20/70.89 | 43.91/91.79/59.40 | 69.74/10.52/18.28 |
| order_04 | 54.71 | 49.73 | 84.89/49.74/62.73 | 42.21/93.50/58.16 | 78.38/17.26/28.29 |
| order_05 | 59.29 | 52.57 | 83.31/64.97/73.01 | 45.38/90.60/60.47 | 80.00/14.29/24.24 |
| order_06 | 57.67 | 54.44 | 86.17/52.73/65.43 | 44.55/91.45/59.91 | 70.43/25.99/37.97 |

## few_shot 20261013 demonstration seed 43

Source: `results/bridge_few_shot/20261013T011337474051Z`. Mean accuracy: 60.08%; macro-F1: 56.12%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 66.80 | 81.08 | 73.11 |
| harmless | 50.53 | 54.90 | 52.58 |
| antibias | 61.13 | 34.09 | 42.66 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| seed_43/order_01 | 59.18 | 53.30 | 63.71/85.94/73.17 | 50.23/55.04/52.53 | 65.00/23.21/34.21 |
| seed_43/order_02 | 59.77 | 55.11 | 66.21/81.12/72.91 | 50.14/60.00/54.63 | 62.96/26.98/37.78 |
| seed_43/order_03 | 58.70 | 53.35 | 63.75/85.42/73.01 | 49.19/51.79/50.46 | 61.79/25.99/36.59 |
| seed_43/order_04 | 60.37 | 56.71 | 66.20/80.86/72.80 | 50.92/56.58/53.60 | 62.83/33.53/43.73 |
| seed_43/order_05 | 61.44 | 59.06 | 69.95/78.52/73.99 | 52.06/51.79/51.93 | 56.90/46.63/51.25 |
| seed_43/order_06 | 61.01 | 59.16 | 71.00/74.61/72.76 | 50.64/54.19/52.35 | 57.31/48.21/52.37 |

## few_shot 20261014 demonstration seed 44

Source: `results/bridge_few_shot/20261014T013837808833Z`. Mean accuracy: 58.27%; macro-F1: 53.46%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 70.11 | 72.33 | 71.13 |
| harmless | 47.03 | 70.28 | 56.21 |
| antibias | 61.87 | 22.92 | 33.03 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| seed_44/order_01 | 59.07 | 55.00 | 68.37/76.56/72.24 | 48.48/62.91/54.76 | 59.24/27.98/38.01 |
| seed_44/order_02 | 59.02 | 54.60 | 69.94/73.31/71.58 | 47.61/69.91/56.65 | 64.25/24.60/35.58 |
| seed_44/order_03 | 58.54 | 53.81 | 69.49/74.74/72.02 | 47.02/67.52/55.44 | 61.78/23.41/33.96 |
| seed_44/order_04 | 55.36 | 48.37 | 70.97/66.54/68.68 | 44.06/77.95/56.30 | 59.80/12.10/20.13 |
| seed_44/order_05 | 59.61 | 55.87 | 69.73/74.09/71.84 | 48.70/67.18/56.47 | 61.97/28.77/39.30 |
| seed_44/order_06 | 58.05 | 53.08 | 72.13/68.75/70.40 | 46.31/76.24/57.62 | 64.20/20.63/31.23 |

## few_shot 20261014 demonstration seed 45

Source: `results/bridge_few_shot/20261014T023855993928Z`. Mean accuracy: 61.38%; macro-F1: 58.42%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 75.51 | 70.29 | 72.76 |
| harmless | 48.89 | 73.73 | 58.71 |
| antibias | 66.17 | 33.47 | 43.80 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| seed_45/order_01 | 62.63 | 58.62 | 76.87/73.57/75.18 | 49.62/78.12/60.69 | 70.15/27.98/40.00 |
| seed_45/order_02 | 61.77 | 58.20 | 78.48/69.79/73.88 | 48.49/79.66/60.28 | 68.08/28.77/40.45 |
| seed_45/order_03 | 60.37 | 56.18 | 75.41/71.09/73.19 | 47.16/76.58/58.37 | 69.40/25.20/36.97 |
| seed_45/order_04 | 59.56 | 56.70 | 70.47/70.83/70.65 | 48.01/68.03/56.29 | 64.06/32.54/43.16 |
| seed_45/order_05 | 63.00 | 61.27 | 75.59/71.35/73.41 | 51.21/68.72/58.69 | 63.40/43.65/51.70 |
| seed_45/order_06 | 60.96 | 59.57 | 76.22/65.10/70.22 | 48.83/71.28/57.96 | 61.96/42.66/50.53 |

## qlora 20261027 training seed 42, LR 0.0002

Source: `results/bridge_qlora/20261027T021438653540Z`. Mean accuracy: 85.95%; macro-F1: 85.76%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 86.61 | 88.41 | 87.50 |
| harmless | 84.60 | 83.59 | 84.09 |
| antibias | 86.46 | 84.92 | 85.69 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 85.95 | 85.76 | 86.61/88.41/87.50 | 84.60/83.59/84.09 | 86.46/84.92/85.69 |
| validation_step_000928 | 84.81 | 84.50 | 84.54/89.71/87.05 | 83.28/81.71/82.48 | 87.18/80.95/83.95 |
| validation_step_001856 | 85.78 | 85.60 | 88.45/86.72/87.57 | 82.45/85.13/83.77 | 85.80/85.12/85.46 |
| validation_step_002784 | 85.95 | 85.76 | 86.61/88.41/87.50 | 84.60/83.59/84.09 | 86.46/84.92/85.69 |

## qlora 20261104 training seed 42, LR 0.0001

Source: `results/bridge_qlora/20261104T034346161259Z`. Mean accuracy: 86.16%; macro-F1: 85.87%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 87.71 | 89.19 | 88.44 |
| harmless | 84.55 | 83.25 | 83.89 |
| antibias | 85.60 | 84.92 | 85.26 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 86.16 | 85.87 | 87.71/89.19/88.44 | 84.55/83.25/83.89 | 85.60/84.92/85.26 |
| validation_step_000928 | 83.74 | 83.39 | 84.59/87.89/86.21 | 81.65/81.37/81.51 | 84.87/80.16/82.45 |
| validation_step_001856 | 86.16 | 85.87 | 87.71/89.19/88.44 | 84.55/83.25/83.89 | 85.60/84.92/85.26 |
| validation_step_002784 | 85.25 | 85.00 | 87.95/86.46/87.20 | 83.73/83.59/83.66 | 83.01/85.32/84.15 |

## qlora 20261106 training seed 43, LR 0.0001

Source: `results/bridge_qlora/20261106T101158535968Z`. Mean accuracy: 84.98%; macro-F1: 84.76%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 87.30 | 86.85 | 87.08 |
| harmless | 82.00 | 82.56 | 82.28 |
| antibias | 84.92 | 84.92 | 84.92 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 84.98 | 84.76 | 87.30/86.85/87.08 | 82.00/82.56/82.28 | 84.92/84.92/84.92 |
| validation_step_000928 | 82.23 | 81.88 | 87.65/83.20/85.37 | 82.07/75.90/78.86 | 75.64/88.10/81.39 |
| validation_step_001856 | 84.17 | 83.92 | 87.79/85.16/86.45 | 82.72/80.17/81.42 | 80.73/87.30/83.89 |
| validation_step_002784 | 84.98 | 84.76 | 87.30/86.85/87.08 | 82.00/82.56/82.28 | 84.92/84.92/84.92 |

## qlora 20261106 training seed 44, LR 0.0001

Source: `results/bridge_qlora/20261106T101401106135Z`. Mean accuracy: 84.87%; macro-F1: 84.70%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 86.01 | 87.24 | 86.62 |
| harmless | 82.22 | 82.22 | 82.22 |
| antibias | 86.21 | 84.33 | 85.26 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 84.87 | 84.70 | 86.01/87.24/86.62 | 82.22/82.22/82.22 | 86.21/84.33/85.26 |
| validation_step_000928 | 82.39 | 82.33 | 89.44/79.43/84.14 | 76.51/82.39/79.34 | 80.37/86.90/83.51 |
| validation_step_001856 | 84.76 | 84.51 | 86.28/87.63/86.95 | 79.84/85.30/82.48 | 88.94/79.76/84.10 |
| validation_step_002784 | 84.87 | 84.70 | 86.01/87.24/86.62 | 82.22/82.22/82.22 | 86.21/84.33/85.26 |

## revised_definition 20261016

Source: `results/bridge_revised_definition/20261016T002218175481Z`. Mean accuracy: 57.03%; macro-F1: 57.13%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 85.23 | 49.61 | 62.72 |
| harmless | 47.34 | 56.24 | 51.41 |
| antibias | 48.81 | 69.25 | 57.26 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 57.03 | 57.13 | 85.23/49.61/62.72 | 47.34/56.24/51.41 | 48.81/69.25/57.26 |

## revised_definition 20261016

Source: `results/bridge_revised_definition/20261016T180352361646Z`. Mean accuracy: 57.03%; macro-F1: 57.13%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 85.23 | 49.61 | 62.72 |
| harmless | 47.34 | 56.24 | 51.41 |
| antibias | 48.81 | 69.25 | 57.26 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 57.03 | 57.13 | 85.23/49.61/62.72 | 47.34/56.24/51.41 | 48.81/69.25/57.26 |

## revised_definition 20261022

Source: `results/bridge_revised_definition/20261022T225110317509Z`. Mean accuracy: 57.03%; macro-F1: 57.13%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 85.23 | 49.61 | 62.72 |
| harmless | 47.34 | 56.24 | 51.41 |
| antibias | 48.81 | 69.25 | 57.26 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 57.03 | 57.13 | 85.23/49.61/62.72 | 47.34/56.24/51.41 | 48.81/69.25/57.26 |

## revised_definition_few_shot 20261016 demonstration seed 43

Source: `results/bridge_revised_definition_few_shot/20261016T002929769580Z`. Mean accuracy: 62.15%; macro-F1: 60.58%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 76.71 | 73.13 | 74.63 |
| harmless | 52.85 | 47.72 | 50.05 |
| antibias | 53.19 | 62.17 | 57.04 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| seed_43/order_01 | 62.90 | 60.86 | 73.32/77.99/75.58 | 52.98/53.16/53.07 | 56.95/51.19/53.92 |
| seed_43/order_02 | 63.60 | 62.44 | 79.00/72.01/75.34 | 54.42/53.68/54.04 | 54.14/62.30/57.93 |
| seed_43/order_03 | 61.28 | 58.63 | 70.62/79.82/74.94 | 52.03/39.49/44.90 | 53.94/58.33/56.05 |
| seed_43/order_04 | 62.57 | 61.08 | 75.34/73.18/74.24 | 54.26/46.84/50.28 | 53.80/64.68/58.74 |
| seed_43/order_05 | 61.71 | 60.49 | 80.42/70.05/74.88 | 52.50/46.67/49.41 | 50.15/66.47/57.17 |
| seed_43/order_06 | 60.85 | 59.96 | 81.58/65.76/72.82 | 50.94/46.50/48.61 | 50.14/70.04/58.44 |

## revised_definition_few_shot 20261016 demonstration seed 44

Source: `results/bridge_revised_definition_few_shot/20261016T181120551089Z`. Mean accuracy: 60.51%; macro-F1: 59.95%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 81.20 | 61.87 | 70.19 |
| harmless | 49.37 | 59.17 | 53.32 |
| antibias | 54.21 | 59.99 | 56.34 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| seed_44/order_01 | 60.64 | 59.78 | 83.36/63.93/72.37 | 51.87/44.96/48.17 | 48.88/73.81/58.81 |
| seed_44/order_02 | 61.77 | 61.49 | 81.41/61.59/70.13 | 50.80/59.83/54.95 | 55.20/64.29/59.40 |
| seed_44/order_03 | 61.17 | 60.43 | 79.78/65.76/72.09 | 51.37/51.28/51.33 | 51.72/65.67/57.87 |
| seed_44/order_04 | 59.02 | 58.77 | 80.47/58.46/67.72 | 46.13/64.27/53.71 | 55.99/53.77/54.86 |
| seed_44/order_05 | 62.63 | 62.10 | 81.58/64.58/72.09 | 51.17/63.76/56.77 | 56.54/58.33/57.42 |
| seed_44/order_06 | 57.84 | 57.12 | 80.63/56.90/66.72 | 44.86/70.94/54.97 | 56.92/44.05/49.66 |

## revised_definition_few_shot 20261022 demonstration seed 45

Source: `results/bridge_revised_definition_few_shot/20261022T225813702433Z`. Mean accuracy: 60.68%; macro-F1: 59.84%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 80.63 | 65.49 | 72.21 |
| harmless | 50.61 | 50.37 | 50.28 |
| antibias | 50.82 | 65.31 | 57.05 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| seed_45/order_01 | 61.93 | 60.86 | 80.36/69.79/74.70 | 51.97/51.97/51.97 | 51.24/61.51/55.91 |
| seed_45/order_02 | 61.93 | 61.46 | 82.43/63.54/71.76 | 50.63/61.88/55.69 | 54.55/59.52/56.93 |
| seed_45/order_03 | 60.20 | 58.76 | 78.67/69.14/73.60 | 51.26/41.71/45.99 | 48.58/68.06/56.69 |
| seed_45/order_04 | 59.34 | 58.55 | 78.24/63.67/70.21 | 49.82/46.67/48.19 | 49.71/67.46/57.24 |
| seed_45/order_05 | 60.80 | 59.94 | 80.87/65.49/72.37 | 51.40/47.18/49.20 | 50.14/69.44/58.24 |
| seed_45/order_06 | 59.88 | 59.51 | 83.22/61.33/70.61 | 48.58/52.82/50.61 | 50.69/65.87/57.29 |

## two_stage 20261015

Source: `results/bridge_two_stage/20261015T234231102657Z`. Mean accuracy: 46.04%; macro-F1: 44.62%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 91.55 | 25.39 | 39.76 |
| harmless | 44.30 | 74.36 | 55.52 |
| antibias | 33.99 | 44.64 | 38.59 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 46.04 | 44.62 | 91.55/25.39/39.76 | 44.30/74.36/55.52 | 33.99/44.64/38.59 |

## two_stage_revised_definition 20261023

Source: `results/bridge_two_stage_revised_definition/20261023T000312979792Z`. Mean accuracy: 47.87%; macro-F1: 47.10%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| harmful | 91.55 | 25.39 | 39.76 |
| harmless | 45.57 | 56.24 | 50.34 |
| antibias | 39.59 | 72.42 | 51.19 |

Individual orders and epochs (step 928 = epoch 1; 1856 = epoch 2; 2784 = epoch 3):

| Run | Accuracy | Macro-F1 | Harmful P/R/F1 | Harmless P/R/F1 | Antibias P/R/F1 |
|---|---:|---:|---|---|---|
| Final / selected checkpoint | 47.87 | 47.10 | 91.55/25.39/39.76 | 45.57/56.24/50.34 | 39.59/72.42/51.19 |

## Results not available for comparison

The October 29 QLoRA run has no final per-class evaluation locally. Speed benchmarks and the failed stability run do not establish full-validation quality. Alpha-16 job 3590186 was last reported running; its results are not available locally. The 7B pilot job 3590257 completed, but only the pasted tail is available. Its final order achieved 58.33% accuracy and 57.15% macro-F1 on 36 balanced examples; it cannot be ranked against these full-validation runs. Full 7B evaluation results are not available locally.

Checked 67 prediction files: recomputed accuracy, macro-F1, and per-class scores match available saved metrics. Epoch per-class metrics above were calculated from predictions.
