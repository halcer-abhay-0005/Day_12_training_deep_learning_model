# Day 12 experiment table

Rule, written before the run: mean paired PR-AUC gain over the anchor is larger than the std of the fold deltas, and the gain is positive in >= 2/3 folds.

| Variant | Factor | One change | Params | Dev PR-AUC | ± fold sd | vs anchor | Folds + | Best epoch | Updates | Seconds | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `D0_anchor` | reference | Day 11 selected config (adam 1e-3, batch 128, L2 1e-2, patience 12) | 3649 | **0.6696** | 0.0439 | +0.0000 ±0.0000 | 0/3 | 81.0 | 1677 | 0.53s | reference |
| `D1_batch32` | batch size | batch 32 instead of 128 (112 updates/epoch on the largest fold) | 3649 | **0.6706** | 0.0397 | +0.0009 ±0.0043 | 2/3 | 39.3 | 3654 | 0.52s | rejected - gain smaller than fold-to-fold spread |
| `D2_batch512` | batch size | batch 512 instead of 128 (7 updates/epoch on the largest fold) | 3649 | **0.6567** | 0.0517 | -0.0129 ±0.0094 | 0/3 | 120.0 | 640 | 0.54s | rejected - mean change -0.0129 is not positive |
| `D3_sgd_lr0.1` | optimiser | plain SGD lr=0.1 instead of Adam | 3649 | **0.6638** | 0.0541 | -0.0059 ±0.0124 | 2/3 | 112.0 | 2233 | 0.59s | rejected - mean change -0.0059 is not positive |
| `D4_momentum_lr0.05` | optimiser | SGD with momentum 0.9, lr=0.05 instead of Adam | 3649 | **0.6745** | 0.0521 | +0.0049 ±0.0093 | 2/3 | 37.7 | 916 | 0.24s | rejected - gain smaller than fold-to-fold spread |
| `D5_adam_lr1e-2` | learning rate | Adam lr=1e-2 (10x the anchor) | 3649 | **0.6714** | 0.0453 | +0.0017 ±0.0017 | 3/3 | 24.0 | 752 | 0.24s | rejected - gain smaller than fold-to-fold spread |
| `D6_adam_lr1e-4` | learning rate | Adam lr=1e-4 (10x below the anchor) | 3649 | **0.6289** | 0.0619 | -0.0407 ±0.0180 | 0/3 | 120.0 | 2320 | 0.71s | rejected - mean change -0.0407 is not positive |
| `D7_dropout_0.2` | generalisation | inverted dropout, keep_prob 0.8, no other change | 3649 | **0.6737** | 0.0453 | +0.0040 ±0.0047 | 2/3 | 109.0 | 2204 | 0.87s | rejected - gain smaller than fold-to-fold spread |
| `D8_no_early_stop` | generalisation | no early stopping, fixed 60 epochs, no best-epoch restore | 3649 | **0.6658** | 0.0477 | -0.0039 ±0.0044 | 0/3 | 60.0 | 1160 | 0.35s | rejected - mean change -0.0039 is not positive |
| `D9_no_shuffle` | training control | batches in file order every epoch (chronological, no permutation) | 3649 | **0.6648** | 0.0456 | -0.0048 ±0.0036 | 0/3 | 78.7 | 1627 | 0.49s | rejected - mean change -0.0048 is not positive |
| `D10_batch512_lr4e-3` | batch size x lr | batch 512 with lr 4e-3, the linear-scaling guess for 4x the batch | 3649 | **0.6694** | 0.0443 | -0.0002 ±0.0019 | 2/3 | 65.0 | 419 | 0.36s | rejected - mean change -0.0002 is not positive |
