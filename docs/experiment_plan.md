# Day 12 experiment plan (written before the run)

I am writing the hypotheses down before training anything, because the whole point of the
day is controlled experiments. If I look at the numbers first and describe the hypothesis
afterwards, I am not running an experiment, I am writing a story about a result.

Everything here refers to the same ANN and the same three folds as Day 11. Anything I
changed after seeing results is listed as a deviation at the bottom, not edited into the
plan.

## Setup that does not move

- Task and data are unchanged from Day 11: 6,000 synthetic support tickets, predict
  `breached_sla` at ticket creation. Frozen file `data/tickets.csv` (sha256 recorded in
  `results/results.json`), generator seed 42.
- Development block is the first 4,800 rows; the last 1,200 rows stay sealed as test.
- Three expanding folds over development (`TimeSeriesSplit`): train 1,200 / 2,400 / 3,600
  rows, validate the next 1,200 each. Preprocessing is fitted inside each fold on that
  fold's training rows only.
- Primary metric: dev PR-AUC (average precision) on the breach class, mean of the three
  folds. Secondary: ROC-AUC, log-loss, F1 at 0.5, best epoch, wall-clock seconds, and
  number of parameter updates.
- Anchor: `D0_anchor` = the Day 11 selected configuration, retrained here from scratch so
  this table has its own reference row: MLP 23-64-32-1, ReLU, Adam `lr=1e-3`,
  batch 128, L2 `1e-2`, no dropout, early stopping on validation log-loss with patience 12,
  max 120 epochs, seed 42. Day 11 reported 0.6696 ± 0.0439 for this config; I expect this
  run to land within about ±0.01 of that, and if it does not, the difference is the first
  thing I investigate.
- Decision rule for "the change did something": mean paired gain over the anchor is larger
  than the standard deviation of the three per-fold deltas, and the gain is positive in at
  least two of the three folds. Same rule as Day 11, kept deliberately boring.

## Two factors I am testing (Task A)

### Factor 1 — batch size

Rows per update: 32, 128, 512, at the anchor's epoch budget and learning rate.

Hypothesis H1: at an equal number of **epochs**, dev PR-AUC will order 32 > 128 > 512.
Reason: one epoch of batch 32 makes `3600/32 = 112` updates on the largest fold against
`7` for batch 512, so "one epoch" is not the same amount of optimisation. Batch 32 should
reach a good fit sooner and therefore score higher inside a 120-epoch cap.

The part that makes this worth running: I expect most of that gap to disappear when the
curves are compared at an equal number of **updates**, not epochs. If the gap survives at
equal updates, the batch size is changing the solution and not just the speed, which is a
different and more interesting claim. Falsified if 512 is not the lowest at equal epochs,
or if 32 still wins by more than ~0.01 PR-AUC at equal updates.

### Factor 2 — optimiser and learning rate

Three optimisers on the same model: plain SGD (`lr=0.1`), SGD with momentum 0.9
(`lr=0.05`), Adam (`lr=1e-3`). Plus two deliberately wrong Adam learning rates:
`1e-2` (too high) and `1e-4` (too low).

Hypothesis H2a: at 120 epochs, momentum ≈ Adam > plain SGD. Plain SGD has to cover the
same distance with a fixed, isotropic step and no per-parameter scaling, so inside a fixed
epoch budget it should be the weakest. Momentum should claw back most of the gap.

Hypothesis H2b: Adam at `1e-2` will not produce NaNs — Adam's update is normalised by the
running RMS, so the step is roughly `lr` regardless of gradient size — but it will peak
early, oscillate in validation loss, and lose at least 0.02 PR-AUC against the anchor.
Falsified if it matches the anchor.

Hypothesis H2c: Adam at `1e-4` will not have finished by epoch 120: best epoch within 5 of
the cap and validation PR-AUC still rising at the end. This is the underfitting failure
mode, and the curve should look like a straight line that is still descending.

Separately from the fold matrix, I will sweep learning rate on **one fold only**
(`1e-4 … 1e-2` for Adam, `1e-3 … 0.5` for SGD/momentum) to get a sensitivity curve rather
than five points. One fold, clearly labelled, because a sweep across three folds is compute
I do not need to make the point.

### Training control I am also checking — shuffle

`D9_no_shuffle` = anchor with the per-epoch permutation removed, so every epoch feeds the
same chronologically ordered batches. Hypothesis H3: it will lose at least 0.01 PR-AUC.
The data is time-ordered and the breach rate drifts across the year, so fixed-order
batches make each gradient sequence systematically stale; shuffling is the cheap fix.

## Generalisation knobs (study block 3, not a new factor)

These are one-change variants off the anchor, chosen to see which mitigation actually pays
on a small tabular problem:

- `D7_dropout_0.2` — inverted dropout on both hidden layers, `keep_prob=0.8`.
  Hypothesis: within ±0.01 of the anchor, probably slightly worse. Day 11 implemented
  dropout but never selected it, and with 3,840 rows and 23 features there is not much
  co-adaptation to break. Falsified (in an interesting way) if it gains more than 0.01.
- `D8_no_early_stop` — fixed 60 epochs, no validation checkpoint. Hypothesis: loses at
  least 0.01 against the anchor and ends with a visibly wider train/validation gap. This
  is the direct measurement of what early stopping buys on this configuration.
- Weight decay is not re-tested as a knob because Day 11 already spent its budget there
  (`l2=1e-4` vs `1e-2` was worth +0.04). It stays fixed at the anchor value and is treated
  as established rather than re-litigated.

## Reproducibility (study block 4, Task D)

1. Retrain the anchor twice with the same seed in the same process; predictions must be
   bit-identical, not merely close. A test asserts this on a small fixture, and the run
   asserts it on fold 2 of the real data.
2. Retrain the anchor on seeds 42/43/44 and report the spread. Day 11 saw 0.6994 / 0.7050 /
   0.7109 validation PR-AUC at the final fold, so a ±0.01 seed band is my expectation.
3. Checkpoint the anchor with `save_bundle`, reload it in a fresh object, and assert the
   reloaded model predicts exactly the same probabilities. A checkpoint that cannot be
   reloaded is decoration.
4. Capture the environment (Python, numpy, pandas, sklearn, matplotlib, platform), the
   dataset hash, the fold boundaries with row ids and timestamps, and the full config of
   every variant in `results/results.json`.
5. Everything is one command: `python src/run_experiments.py`. The matrix uses per-variant
   seeds fixed at 42 so the table is a record, not a memory.

## What I will report if the hypotheses are wrong

Whatever the table says. The report separates "what changed the score", "what only changed
the speed", and "what I still cannot tell apart given three folds and ±0.04 fold noise".
A result that contradicts a hypothesis gets the same space as one that confirms it — Day 11
already had one of those (the reason I gave for L2 was only half right), and it was the most
useful paragraph in that README.

## Deviations (written after the run)

The plan above is unchanged. These are the places the run departed from it.

1. **One variant was added: `D10_batch512_lr4e-3`.** The plan compares the batch variants at
   equal updates using the existing curves. That comparison is one-sided: it shows the large
   batch tracking the anchor early, but not whether the large batch could reach the anchor's
   score with a bigger step. Adding batch 512 with `lr=4e-3` (linear scaling) answers that,
   and it is the row that decided how I read `D2`. It was added while writing the matrix,
   not after seeing a score, and it is flagged here rather than folded into the hypothesis.
2. **The anchor matched Day 11 exactly, not "within ±0.01".** Same numbers to four decimals,
   same per-fold scores. Stronger than planned; it also means the plan's "if it does not
   match, investigate" branch was not exercised.
3. **The learning-rate sweep was run as planned but with one addition:** momentum and SGD
   grids included `0.3`. That point is where the "too high" failure finally appeared, so it
   turned out to be the most useful point in the sweep.
4. **The hypotheses were not all supported, and three were wrong in size:**
   - H1 (batch ordering at equal epochs) held: 32 > 128 > 512. The predicted size did not:
     batch 32 gained +0.0009, not a meaningful margin.
   - H2a (momentum ≈ Adam > SGD) held in order, all inside the noise band.
   - H2b (Adam `1e-2` loses ≥0.02) was **falsified**: +0.0017, 3/3 folds, no score loss.
     The high-lr failure showed up in momentum at `0.3` instead.
   - H2c (Adam `1e-4` underfits) was confirmed: -0.0407, best epoch pinned at the cap.
   - H3 (no shuffling loses ≥0.01) was **wrong in size**: -0.0048, negative on 3/3 folds.
   - The dropout hypothesis ("slightly worse") was **wrong in sign**: +0.0040.
   - The no-early-stopping hypothesis (≥0.01 loss) was **wrong in size**: -0.0039.
5. **The decision rule rejected every challenger, including the two rows with a positive mean
   (`D4`, `D7`).** That was the rule working, not a deviation from it, but it is worth
   recording that no variant replaced the anchor. The anchor from Day 11 is still the
   configuration I would ship.
6. **Patience is still counted in epochs.** The plan did not call this out as a confound and
   the batch comparison suffers for it: batch 32 gets 113 extra updates inside one patience
   window, batch 512 gets 8. The report says so, and counting patience in updates is the
   first thing I would change next time.
