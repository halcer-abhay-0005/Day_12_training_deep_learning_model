# Day 12 study notes

Four hours of study, one output per block, then the viva answers. Every number quoted here
comes from `results/` — the table, the histories, the sweep — so the notes can be checked
against the run instead of being taken on trust.

## 1. Training controls — epochs, batch size, shuffle, validation (60 min)

The three units that people mix up:

- **Epoch**: one full pass over the training rows.
- **Batch**: the chunk used for one gradient estimate and one weight update.
- **Update (step)**: one application of the optimiser.

One epoch contains `ceil(n_rows / batch_size)` updates. On the final fold (3,600 training
rows) that is 29 updates per epoch at batch 128, 113 at batch 32, and 8 at batch 512. The
anchor stopped at epoch 73, so it made **2,117 updates out of a possible 3,480**. That is
the number that makes batch results comparable, and it is why the table has an updates
column rather than just an epochs column.

**Epochs.** More epochs is not automatically more learning. In the sweep, Adam at `lr=1e-4`
ran to the 120-epoch cap on every fold and was still improving when the budget ran out
(validation loss 0.657 → 0.630 over the last ten epochs) while scoring 0.0407 below the
anchor. The same 120 epochs at `lr=1e-3` were enough: it peaked at epoch 61 and spent the
remaining patience epochs confirming the peak. An epoch budget is only meaningful next to a
learning rate and a batch size; on its own it says nothing.

**Batch size.** Changes two things at once: how many updates you get per pass, and how noisy
each update is. Batch 32 more than doubled the update count against the anchor and scored +0.0009 —
noise, not progress. Batch 512 cut updates to 640 for the whole run and scored -0.0129, but
at a matched 640 updates it was level with the anchor (0.6292 vs 0.6315 on the final fold).
The same batch 512 with `lr=4e-3` recovered the score in 419 updates. So the batch size
mostly moved the *budget*, and only through the budget did it move the score. This is also
the honest reason the comparison is not perfectly clean: my patience is counted in epochs,
so batch 32 gets 113 extra updates inside one patience window and batch 512 gets 8.

**Shuffle.** With `shuffle=False` every epoch replays the same chronological batches, so each
epoch's gradient sequence has the same bias and the model sees a non-stationary ordering
over and over. Measured cost: -0.0048, negative in all three folds, and on the final fold it
never reached a 0.66 validation PR-AUC. Under the fold spread, so not a claim, but the sign
was unanimous and the fix is one line, so it stays on.

**Validation strategy.** Two decisions hide here. First, the validation block is a block in
*time* (Jul–Sep), not a random 20%, because a random split would let a July ticket help
predict a March one. Second, the same block is used for early stopping and for scoring.
That makes every fold score slightly optimistic — by the same amount for every row of the
table, so the deltas are still usable, but the absolute number is not a clean estimate.
A separate audit block would remove the optimism and cost another 960 rows; on 4,800 rows I
chose the simpler split and say so.

## 2. Optimisers and learning rate (60 min)

All three optimisers are the same family with different memory. In one line each, with `g`
the gradient:

- **SGD**: `w -= lr * g`. One knob, isotropic step. Verified against a hand calculation in
  `test_plain_sgd_step_is_exactly_lr_times_gradient`.
- **Momentum**: `buf = 0.9*buf + g; w -= lr*buf`. Direction persists between batches, so
  consistent gradients accelerate and inconsistent ones cancel. Verified with a two-step
  hand calculation.
- **Adam**: keeps a moving average of `g` and of `g²`, and divides one by the square root of
  the other. The step is roughly `lr` regardless of gradient scale, which is why its first
  step moved a weight by -0.1001 when the gradient was -0.1881 at `lr=0.1` (the Day 11
  worked example).

Measured on this problem, with the same network and folds:

| Setting | Dev PR-AUC | Updates | Seconds | What the diagnostics said |
|---|---|---|---|---|
| Adam 1e-3 (anchor) | 0.6696 | 1,677 | 0.53 | final grad norm 0.038, val-loss volatility 0.0005 |
| Adam 1e-2 | 0.6714 | 752 | 0.22 | grad norm 0.162 (4x), volatility 0.0031 (6x), peaks at epoch 24 |
| Adam 1e-4 | 0.6289 | 2,320 | 0.68 | still falling at the cap, gap 0.040 — underfit |
| SGD 0.1 | 0.6638 | 2,233 | 0.59 | peaks at 112, needs the whole budget |
| Momentum 0.05 | 0.6745 | 916 | 0.24 | peaks at 38, hits 0.66 in 435 updates |
| Momentum 0.3 (sweep) | 0.6191 | 435 | 0.11 | peaks at epoch 3; one big step plus velocity |
| SGD 0.3 (sweep) | 0.6713 | 1,421 | 0.35 | grad norm 0.265, volatility 0.019 — noisy path, early stop rescued it |

Reading that table carefully:

- Adam's usable band here is one order of magnitude wide (`1e-3` to `1e-2`) and flat inside
  it. Below the band it underfits; above it, within the range I tested, it just gets noisier.
  My pre-registered guess that `1e-2` would cost 0.02 was wrong, and that is the single most
  useful correction of the day.
- Momentum's "too high" is a different shape: at 0.3 the run ends almost immediately. The
  velocity buffer compounds an oversized step, so the model overshoots into a bad region and
  validation peaks at epoch 3. This is the classic high-lr picture, it just arrives 30x
  later in the parameter than I expected.
- A good score can hide a bad optimisation path. SGD at 0.3 is the top of the sweep
  (0.6713) with the noisiest curve in the experiment. Early stopping caught a lucky
  excursion. I would not choose it, and that is a judgement made from the curve and the
  gradient norm, not from the score.
- The learning rate is not one number to tune; it is a number to tune *per optimiser and
  per batch size*. The honest summary is: the cost of too low is underfitting (slow, big,
  measurable); the cost of too high depends on what the optimiser does with the step
  (compounding for momentum, normalised for Adam).

## 3. Generalisation — choosing a mitigation from symptoms (60 min)

The regularisers I now have in the code, and what each one did here:

- **Weight decay (L2)**: penalises large weights, keeps the model smooth. Established on
  Day 11: `1e-4 → 1e-2` was worth +0.04 PR-AUC, and the mechanism was not a smaller gap but
  a longer useful training window (best epoch moved from 14–16 to 61–99). Not re-run today;
  re-running a known result is not an experiment.
- **Dropout 0.2**: zeroes and rescales hidden activations during training only. Measured:
  gap 0.102 → 0.076, best epoch 81 → 109, score +0.0040. Real effect on the gap, not
  measurable on the score.
- **Early stopping**: stops when validation loss stops improving (patience 12). Measured:
  the no-stopping variant lost 0.0039 with 0/3 folds; the anchor saved 47 epochs of compute
  (stopped at 73, cap 120). Cheap insurance, not a jackpot.
- **Data augmentation**: not appropriate here. On images it synthesises plausible new
  examples; on a 23-column ticket table there is no symmetry to exploit, and adding noise or
  interpolating rows between classes would change the problem rather than regularise it.
  Saying "not applicable" is the correct output of this block for tabular data of this size.

The symptom → action table I actually use:

| What the curves show | Diagnosis | First move | Not the first move |
|---|---|---|---|
| Train and validation both high, validation still falling at the cap | underfitting | raise lr, widen, train longer | adding dropout or weight decay |
| Train falling, validation turned up, gap widening | overfitting | early stop, dropout, weight decay, more data | more epochs |
| Validation jumps around, gradient norm high, best epoch very early | lr too high for this optimiser | lower lr (or clip) | adding regularisation |
| Validation flat for 20+ epochs, train still creeping down | run is done | stop / reduce epochs | more capacity |
| Both losses low and flat, small gap, score still mediocre | possibly label noise | check the data | more layers |

The row that fooled me is visible in `gap_vs_epoch.png`: `D6` (lr 1e-4) has the smallest
gap in the table (0.040) and the worst score (0.629). An underfit model is also
well-generalised — it has learned little to overfit. So the gap is a diagnostic, not a
verdict, and it has to be read next to the score and the epoch where the run peaked.

## 4. Reproducibility (60 min)

What "repeatable enough to compare" means in practice, and what I did about it:

- **Seeds.** One seed controls initialisation *and* the batch permutations: `rng =
  default_rng(seed)`, then `rng.permutation` per epoch. Nothing else in the loop is random
  (dropout draws from the same rng, but the anchor has dropout off). Two runs at seed 42 on
  the same fold produced identical parameter arrays and identical 2,117 updates; the max
  probability difference is exactly 0.0. That is asserted in the run script and in
  `tests/test_training.py`, so it cannot regress quietly.
- **Seeds are not a nuisance, they are the error bar.** The same config at seeds 42/43/44 on
  the final fold scored 0.6645 / 0.6725 / 0.6785, sd 0.0070. Any effect smaller than that is
  not an effect, which is why momentum (+0.0049) and dropout (+0.0040) stay rejected even
  though their sign is positive.
- **Checkpoints.** `save_bundle` writes the weights and the preprocessing state (medians,
  one-hot levels, means, stds) plus the config, threshold, best epoch and update count into
  one `.npz` as JSON + arrays. The run reloads it and asserts the predictions are identical
  before writing results; measured difference 0.0. A model artefact that cannot be reloaded
  with identical predictions is not a checkpoint, it is a souvenir.
- **Environment capture.** Python 3.15.2, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0,
  matplotlib 3.11.2, macOS arm64 — written into `results/results.json` next to the dataset
  sha256 and the fold row ranges with date spans.
- **Experiment records.** Each variant's full config and change description is stored, the
  per-fold metrics are in the CSV, and the per-epoch histories are in
  `results/histories.json` so any curve can be redrawn without retraining. The log carries
  timestamps for each phase.
- **What is *not* guaranteed.** Bit-identical results on a different machine, BLAS or thread
  count. Floating-point summation order can differ in the last bits, and a different last
  bit can flip an early-stopping decision one epoch. The parts that survive a machine change
  are the frozen folds, the configs, the seed protocol, and the rule — which is exactly why
  those are the things written down rather than the final float.
- **One look at test.** Not used today. If I had ranked eleven configs on the test block I
  would have burned it for a training question. The fold protocol is the instrument; test is
  for the final claim, on another day.

## Technical viva — answers without notes

**1. What happens if the learning rate is too high?**

The step overshoots the minimum it was aiming at. Early on, the loss can go down and then up
again, validation loss bounces, and in the worst case it diverges. But the size of "too high"
depends on the optimiser, and this run measured that rather than assuming it. With momentum
at `lr=0.3`, validation loss peaked at epoch 3 and the run was finished by epoch 15: the
velocity buffer compounds the oversized step, so it is not just a big step, it is a big step
that keeps agreeing with itself. With Adam, `lr=1e-2` did **not** collapse — its update is
normalised by the running RMS, so the effective step stays near `lr`; it lost no score, but
its gradient norm was four times the anchor's and its validation loss moved six times as
much between epochs, which is the instability showing up in the diagnostics before the
score. Plain SGD at 0.3 sat in between: a decent score (0.6713) from a path with 37x the
anchor's validation volatility. So the symptom to check is the curve and the gradient norm,
not just the final metric: a high learning rate can produce a fine-looking score through
early stopping while the optimisation underneath it is thrashing.

**2. How does early stopping work?**

Hold out a validation block, evaluate validation loss after every epoch, keep a copy of the
weights whenever it improves by more than `min_delta`, and if it fails to improve for
`patience` epochs in a row, stop and restore the best copy. In this run: patience 12,
`min_delta 1e-5`, the anchor peaked at epoch 61 on the final fold and stopped at 73, so it
restored epoch 61 and threw away 12 epochs of drift. Two honest caveats. It spends the
validation rows — 960 of 4,800 here — that could otherwise be training data, and today it
bought about 0.0039 PR-AUC plus 47 epochs of compute, so on this configuration it is cheap
insurance rather than a big win. And it is only as good as the validation block: if that
block is not representative (mine is a time block from a drifting process), it can stop at
the wrong place, and the "best" epoch is then optimistic on the score for the same reason.

**3. Why might a larger batch change optimisation behaviour?**

Two mechanisms, and this run separates them. First, arithmetic: a larger batch means fewer
updates per epoch — 8 instead of 29 on the final fold — so at a fixed learning rate each
epoch takes a smaller total step and the model is starved of updates inside a fixed epoch
budget. That is what happened at batch 512: -0.0129 overall, best epoch pinned at the 120
cap, and at a matched 640 updates it was level with the anchor, not worse. Second, noise: a
bigger batch gives a lower-variance gradient estimate, and the noise in small-batch gradients
acts as a mild regulariser that can help generalisation. I did not see a benefit from that
noise here — batch 32 was +0.0009 for more than twice the updates. The clean evidence for the
first mechanism is `D10`: batch 512 with `lr=4e-3`, the linear-scaling guess, recovered
0.6694 in 419 updates. So on this problem the large batch was underfed, not worse; and
because my patience counter is in epochs, a small batch also gets many more updates before
the counter expires, which is a confound I would fix by counting patience in updates.

**4. Why is one run not always enough to claim a result?**

Because the run is a draw from at least two distributions: the fold split and the
initialisation/batch order. Here, the same config at three seeds moved the final-fold score
by 0.014 (sd 0.0070), and the three folds differ from each other by up to 0.09. The effects
I measured today are mostly 0.004–0.005, which is smaller than both. A single run would have
made `D4` (momentum, 0.6745) look like the winner and `D3` (SGD, 0.6638) look like a loser;
the paired deltas say the first is inside the fold spread and the second is +0.0005/+0.002
on two of three folds. That is why I pre-registered a rule that needs the mean gain to beat
the spread *and* to win in at least two folds, why the report quotes the seed band, and why
anything under that band is reported as "not resolved" rather than as zero. The one result I
do trust, the too-low learning rate at -0.0407 with 0/3 folds, is trusted precisely because
it is several times bigger than every noise source in the study.
