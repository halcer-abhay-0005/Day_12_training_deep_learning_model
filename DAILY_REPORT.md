# Daily report: Day 12

- **Developer:** Abhay Gour
- **Assignment:** Day 12 - Training Deep Learning Models
- **Date:** 2026-12-16
- **Repository:** https://github.com/halcer-abhay-0005/Day_12_training_deep_learning_model.git
- **Pull Request:** N/A - no pull request created

- **Topics learned:** epochs vs batches vs updates, and why an epoch budget only means
  something next to a learning rate and a batch size; how batch size trades updates per
  epoch against gradient noise; what shuffling actually protects against on time-ordered
  data; SGD vs momentum vs Adam as one family with different memory, including what "too
  high" looks like for each; learning-rate sensitivity as a curve rather than a single
  tuned number; dropout, weight decay, early stopping and why data augmentation is the wrong
  answer for this table; reading overfitting and underfitting from curves and the
  train/validation gap; seeds, checkpoints, environment capture and experiment records as
  the four legs of reproducibility.

- **What I can explain without notes:** why the same 120 epochs means 3,480 updates at
  batch 128 and 960 at batch 512, and why that made batch 512 look worse than it is; why
  Adam at `lr=1e-2` did not blow up (normalised step) while momentum at `0.3` finished by
  epoch 15 (velocity compounds the overshoot); why a smaller train/validation gap can mean a
  worse model (lr 1e-4 had the smallest gap and the lowest score); how early stopping picks
  epoch 61 and stops at 73; why a +0.005 row is not a result when the seed band is 0.007 and
  the fold spread is 0.04; why a checkpoint that cannot reload to identical predictions is
  not a checkpoint.

- **Implementation completed:** extended the Day 11 NumPy MLP with a plain-SGD and
  momentum optimiser next to Adam; made optimiser, batch size, shuffling, patience, epoch
  cap, dropout and weight decay configuration rather than hard-coded values; added per-epoch
  train/validation loss and PR-AUC, gradient norm, seconds and update counts to the training
  history; an eleven-variant matrix on three expanding folds with the Day 11 anchor retrained
  in-repo; a learning-rate sweep on the final fold; a same-seed determinism check, a
  three-seed stability check and a checkpoint round-trip; four figures (per-variant curves,
  batch size vs epochs/updates, learning-rate sweep, gap vs best epoch); a pre-registered
  plan and a post-run deviations list; 28 tests.

- **Tests/experiment results:** 28 passed in ~2.9 s (`results/pytest.log`). Anchor (Day 11
  config) retrained today: **0.6696 ± 0.0439**, identical to Day 11 fold for fold. Changes
  that cleared the fold noise: **lr 1e-4: -0.0407** (0/3 folds, best epoch at the cap,
  still falling) and **batch 512 at lr 1e-3: -0.0129** (0/3, best epoch at the cap).
  Everything else landed inside ±0.005: momentum +0.0049 (0.6745, 916 updates, 0.24 s vs
  0.53 s), dropout +0.0040 (gap 0.102 → 0.076), Adam 1e-2 +0.0017 (3/3 but a dead heat),
  batch 32 +0.0009, no early stopping -0.0039, no shuffling -0.0048 (0/3 folds).
  Batch 512 with lr 4e-3 recovered 0.6694 at 419 updates on average, so the large-batch loss
  was an update-budget effect. Same seed twice: identical weights, max probability
  difference **0.0**. Seed spread on the final fold: 0.6645 / 0.6725 / 0.6785 (sd 0.0070).
  Checkpoint reload: **0.0** difference. Whole run: 11 variants + sweep + checks in ~30 s.

- **One bug or challenge and its root cause:** the first gradient-check test failed with a
  relative error of exactly 1.0 on `b2` of a small toy network. The backward pass was fine;
  the *test* was wrong. On a toy net the true gradient for that bias was ~1e-9, and
  `gradient_check` divides by `|numeric| + |analytic|`, so it was reporting the relative
  size of nothing over nothing. Root cause: a relative-error test needs a non-degenerate
  gradient to be meaningful. Fix: run the check on real rows from `data/tickets.csv` with a
  narrow network and a fixed seed, where every unit receives gradient (max relative error
  5e-8), and write the reason into the test docstring so the next reader does not "fix" it
  back. A second, smaller one caught while reading the table: the decision message printed
  "gain smaller than fold-to-fold spread" for rows with a *negative* mean, which is
  misleading; the rule now checks `mean <= 0` first and says so.

- **One design decision and why:** retrain the Day 11 anchor inside this repo instead of
  copying yesterday's 0.6696 into the reference row. It costs half a second and it buys two
  things: every delta in the table is between runs made on the same machine, same package
  versions and same frozen folds, and the retrain doubles as a reproducibility test of the
  whole pipeline. It matched Day 11 to four decimals, so the deltas can be read at face
  value. The alternative - comparing today's challengers to a stored number - would have
  made every difference suspect by the size of the environment difference, and the effects
  here are only 0.004.

- **Blocker and what I tried:** no hard blocker, but the statistical one is real and I could
  not fix it with compute. With three folds whose scores range 0.63–0.72 and a seed band of
  0.007, most of the effects worth knowing about (dropout, shuffling, momentum, early
  stopping) are between 0.004 and 0.005 - smaller than both noise sources. I did three
  things instead of pretending: pre-registered the rule so a positive mean could not become
  a headline; reported the seed band next to every small effect; and spent the effort on the
  one comparison where the mechanism could be isolated (batch size at matched updates plus
  the linear-scaling variant), which is where the useful finding came from. The remaining
  question - are those 0.004 effects real? - needs more folds or repeated seeds, not a
  bigger grid on the same three folds.

- **Tomorrow's plan:** carry four concrete items. Count early-stopping patience in
  *updates* rather than epochs, so the batch comparison stops being confounded. Repeat the
  small-effect variants (dropout, momentum, shuffle) over several seeds if the programme
  wants them resolved, and only then consider claiming them. Try dropout and weight decay
  together, since they reduced the gap through different mechanisms and neither moved the
  score alone. And if the next day moves toward evaluation or deployment, score the frozen
  Day 11 configuration once on the sealed test block with the Day 11 harness rather than
  opening it for a training question.

> **Note on the result:** the most valuable output today is not a new configuration - the
> anchor survives every challenger - but the correction of my own intuition. I expected the
> dangerous learning rate to be too high and expected early stopping to be worth about a
> point. The run says too low is the expensive mistake on this model (-0.041), too high is
> survivable under Adam but fatal under momentum at 0.3, and early stopping is worth about
> 0.004 plus some compute. On a synthetic dataset I generated myself, that is still the
> correct reading: these are properties of this network, this table and these folds, not
> universal laws about deep learning.
