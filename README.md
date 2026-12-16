# Day 12: Training Deep Learning Models

Yesterday the job was to build the network and prove the maths. Today the job is the part
that usually gets hand-waved: run controlled training experiments, and work out which
knobs actually change the model, which just change the clock, and which change nothing at
all but feel like they should.

Eleven configurations of the Day 11 network, three folds, one command, about thirty
seconds of compute. The table below is the whole day in one screen, and the short version
is this: **the only changes that clearly moved the score were a learning rate ten times too
low (-0.041 PR-AUC) and a batch size four times too large at the old learning rate
(-0.013).** Momentum, dropout, shuffling and turning off early stopping all landed inside
±0.005, which is smaller than the fold-to-fold spread (±0.04) and smaller than the seed
spread (±0.007). The batch-size result turned out to be a budget story, not a
regularisation story: scale the learning rate with the batch and the score comes back with
four times fewer updates.

And the prediction I was most confident about was wrong. I expected Adam at `lr=1e-2` to
misbehave. It does not; Adam's normalisation absorbs a ten-fold range. The optimiser that
breaks when pushed is momentum.

## Setup and run

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                              # 28 tests, ~3 s
.venv/bin/python src/run_experiments.py          # ~30 s, writes results/
```

Same data and same three folds as Day 11, frozen in `data/tickets.csv` (6,000 rows, 19.3%
breach rate, sha256 recorded in `results/results.json`). The last 1,200 rows stay sealed as
test; today never needed them, because the question is how training behaves, not what the
final model scores. Development is the first 4,800 rows, cut into three expanding folds
(train 1,200 / 2,400 / 3,600, validate the next 1,200). Preprocessing is fitted inside each
fold on that fold's training rows only, exactly as yesterday.

**The anchor is yesterday's selected configuration, retrained here from scratch** (Adam
`lr=1e-3`, batch 128, L2 `1e-2`, early stopping patience 12, seed 42). It scored
**0.6696 ± 0.0439**, which is Day 11's number to four decimal places, fold for fold:
0.6285 / 0.7159 / 0.6645. That is the most useful line in this report, because it means the
deltas below are comparisons between runs made today, and not comparisons against numbers
copied out of yesterday's file.

## The table

Dev PR-AUC is the mean over three folds. "vs anchor" is the mean paired difference with the
spread of the three fold deltas. "Folds +" counts folds where the variant beat the anchor.
The decision rule was written before the run: a change counts only if the mean gain is
larger than the spread of its fold deltas and it wins at least two of three folds.

| Variant | One change | Dev PR-AUC | vs anchor | Folds + | Best epoch | Updates | Seconds | Decision |
|---|---|---|---|---|---|---|---|---|
| `D0_anchor` | Day 11 config | **0.6696** ±0.0439 | - | - | 81 | 1,677 | 0.53 | reference |
| `D1_batch32` | batch 32 | 0.6706 ±0.0397 | +0.0009 ±0.0043 | 2/3 | 39 | 3,655 | 0.51 | rejected, under spread |
| `D2_batch512` | batch 512 | 0.6567 ±0.0517 | -0.0129 ±0.0094 | 0/3 | 120 | 640 | 0.53 | rejected |
| `D3_sgd_lr0.1` | plain SGD | 0.6638 ±0.0541 | -0.0059 ±0.0124 | 2/3 | 112 | 2,233 | 0.59 | rejected |
| `D4_momentum_lr0.05` | SGD + momentum 0.9 | **0.6745** ±0.0521 | +0.0049 ±0.0093 | 2/3 | 38 | 916 | 0.24 | rejected, under spread |
| `D5_adam_lr1e-2` | Adam, 10x lr | 0.6714 ±0.0453 | +0.0017 ±0.0017 | 3/3 | 24 | 752 | 0.22 | rejected, dead heat |
| `D6_adam_lr1e-4` | Adam, lr / 10 | 0.6289 ±0.0619 | **-0.0407 ±0.0180** | 0/3 | 120 | 2,320 | 0.68 | rejected, real damage |
| `D7_dropout_0.2` | dropout, keep 0.8 | 0.6737 ±0.0453 | +0.0040 ±0.0047 | 2/3 | 109 | 2,204 | 0.84 | rejected, under spread |
| `D8_no_early_stop` | fixed 60 epochs | 0.6658 ±0.0477 | -0.0039 ±0.0044 | 0/3 | 60 | 1,160 | 0.34 | rejected |
| `D9_no_shuffle` | file-order batches | 0.6648 ±0.0456 | -0.0048 ±0.0036 | 0/3 | 79 | 1,627 | 0.49 | rejected |
| `D10_batch512_lr4e-3` | batch 512, lr 4e-3 | 0.6694 ±0.0443 | -0.0002 ±0.0019 | 2/3 | 65 | 419 | 0.37 | rejected, dead heat |

Nothing new passed the rule, so the anchor stays the configuration. That is a boring
sentence and it is the correct one. The interesting part is why each row failed, because
"rejected under the spread" covers two very different situations: `D4` and `D7` are
nominally *above* the anchor and I still cannot claim them, while `D2` and `D6` are below it
by more than their own spread and I can.

![Training and validation curves for every variant](results/curves_by_variant.png)

## Factor 1 — batch size was a budget, not a solution

At equal **epochs**, the ordering was what I predicted: 32 (0.6706) > 128 (0.6696) > 512
(0.6567). But the size of the effect was not. Batch 32 makes 3,655 updates against the
anchor's 1,677 and buys **+0.0009**. On the final fold it needed 2,373 updates to reach a
0.66 validation PR-AUC where the anchor needed 1,450, so the extra updates did not buy a
better model; they bought the same model with more noise in the path.

Batch 512 is the row that looks like "large batches hurt". It isn't. Its best epoch is 120
on every fold, which is the epoch cap: early stopping never fired because validation loss
was still falling. At 640 updates — its entire budget — it scores 0.6292 on the final fold
against the anchor's 0.6315 at the same point. The two models are level at equal updates;
the anchor simply gets 1,450 of them before it stops and batch 512 gets 640 before the cap.

The decisive test is `D10`: batch 512 with `lr=4e-3`, the linear-scaling guess. Across folds it averages
**419 updates** against the anchor's 1,677, and it recovers the full table score (0.6694 vs
0.6696); on the final fold it reaches a 0.66 PR-AUC in 504 updates where the anchor needed
1,450. So the large batch was underfed, not worse. The caveat I
keep: my patience counter is in epochs, so one patience epoch is 113 updates for batch 32
and 8 for batch 512, against 29 for the anchor. That confound is baked into `D1` and `D2`,
which is another reason not to read either row as a clean statement about batch size.

![Batch size: epochs versus updates](results/batch_size_updates.png)

## Factor 2 — the learning-rate failure I predicted was not the one that happened

I wrote down that Adam at `1e-2` would "peak early, oscillate and lose at least 0.02". It
peaked early, all right — epoch 24 against 81 — and lost nothing: +0.0017 mean, positive in
all three folds, which the rule still rejects because the deltas are all within 0.004 of
each other. The instability is visible in the final-fold diagnostics, just not in the score: final
gradient norm 0.162 against 0.038 for the anchor, and six times the mean epoch-to-epoch
movement in validation loss. Adam is close to scale-free in its step size, so "too high" has
to mean much higher than I assumed.

The failure mode that *did* cost score was the one I treated as harmless. At `lr=1e-4` the
model simply never arrives: validation loss fell from 0.657 to 0.630 over the last ten
epochs, the best epoch is the cap on all three folds, and PR-AUC drops 0.0407. That is more
than twice its own fold spread (0.0180) and the largest effect in the day.

The sweep on the final fold puts numbers on the shape of the response:

| Optimiser | Learning rates | What happened |
|---|---|---|
| Adam | 1e-4, 3e-4 | never converged inside 120 epochs: 0.6198, 0.6464, best epoch 120 both times |
| Adam | 1e-3, 3e-3, 1e-2 | flat plateau 0.6645 / 0.6652 / 0.6649, peak moves 61 → 31 |
| Momentum | 0.01, 0.03, 0.1 | 0.6656, **0.6700**, 0.6633; peak epoch 114 → 56 → 31 |
| Momentum | 0.3 | breaks: 0.6191, peaks at epoch 3, stops at 15 |
| SGD | 0.01, 0.03, 0.1 | crawls: 0.6036, 0.6337, 0.6666, peak at 120, 120, 99 |
| SGD | 0.3 | 0.6713 but the noisiest run in the sweep (val-loss volatility 0.019, gradient norm 0.265) |

So there is a real "too high", it just belongs to momentum at `lr=0.3`, where a single
oversized step and the velocity buffer agree with each other and the run is finished before
it starts. And SGD at 0.3 scoring 0.6713 is a trap: the score came from early stopping
catching a lucky excursion on a noisy path, not from a stable optimisation. I would not
ship it on that evidence.

![Learning-rate sensitivity](results/lr_sweep.png)

## Optimiser — momentum bought speed, not score

Momentum is the best-looking number in the table (0.6745) and I am not allowed to claim it:
+0.0049 with a 0.0093 spread, and my seed check moves by 0.014 on one fold. What it clearly
did do is finish sooner: 916 updates instead of 1,677, 0.24 s instead of 0.53 s, and on the
final fold it hit a 0.66 validation PR-AUC in 435 updates (0.10 s) where the anchor needed
1,450 (0.40 s). Same score, four times sooner, is a decent reason to prefer it in a
hyperparameter search even if it is not a reason to claim a better model. Plain SGD was
0.0059 behind on the mean while still winning two folds, because fold 0 cost it 0.0202 —
a useful reminder that "2/3 folds positive" and "mean gain" can disagree, which is why the
rule requires both.

## Regularisation — the gap is not the score

- **Dropout 0.2** cut the train/validation loss gap from 0.102 to 0.076 (the only
  structural effect I trust) and moved the score by +0.0040. It also pushed the best epoch
  from 81 to 109, which is the expected pattern: less co-adaptation, slower memorisation.
  Real effect on the gap, no measurable effect on ranking quality at this size.
- **No early stopping** cost 0.0039, not the ~0.011 I predicted. Fixed 60 epochs ends at a
  smaller gap (0.084) purely because it stopped earlier, not because it generalised better.
  This matches Day 11 (-0.0025 on the same question): on this configuration early stopping
  is cheap insurance, not a jackpot. It "costs" the 960 validation rows in the training
  block, and that price is real even when the score difference is not.
- **Weight decay was not re-tested.** Day 11 spent its budget there and the difference
  (1e-4 → 1e-2) was worth +0.04. Re-running it would have been a rerun, not an experiment.

The figure below is the one that changed how I read learning curves. `D6` (lr 1e-4) has the
**smallest** gap in the whole table (0.040) and the **worst** score (0.629), because an
underfit model also has a small gap — both losses are simply high. A narrow gap on its own
is not evidence of a healthy model; it has to be read with the score, the curve shape and
where the best epoch sits relative to the cap.

![Gap versus best epoch](results/gap_vs_epoch.png)

The symptom-to-action table I use now (also in `docs/study_notes.md`): both losses high and
still falling at the cap → underfitting, so raise learning rate or capacity, do not add
regularisation; train down, validation turned up and gap widening → overfitting, so add
dropout or weight decay, stop earlier, or get more data; validation bouncing with a large
gradient norm → learning rate too high; validation flat for 20+ epochs while train creeps
down → the run is done, and more epochs is not the answer.

## Training controls — shuffling and the validation strategy

Turning off the per-epoch permutation cost 0.0048 and lost all three folds, so it is
directionally consistent but, again, under the spread. It also never reached a 0.66
validation PR-AUC on the final fold. The data is chronological and the breach rate drifts,
so fixed-order batches give the same stale gradient sequence every epoch; the fix costs one
line and the downside of keeping it is zero, so shuffling stays on regardless of whether
this run can prove it.

The other half of that study block is the validation strategy itself, and the measured
answer is: the validation block is used for early stopping *and* for scoring, which makes
every fold score slightly optimistic. It is optimistic by the same amount for every variant,
so the deltas survive, but the absolute 0.6696 is not a clean estimate. That is why the
numbers here are compared to each other and not to a claim about the model.

## Runtime

One fit runs 0.22–0.84 s and the entire eleven-variant matrix plus the sweep and the
reproducibility checks takes **~30 s** on this laptop CPU. That is worth stating plainly:
the constraint on this day was statistical power, not compute. I could run a hundred
variants and still not resolve a 0.005 difference with three folds; the honest response was
to spend the time on the diagnostics, not on a bigger grid.

## Reproducibility

- **Same seed twice** (final fold): identical parameter arrays, identical 2,117 updates,
  max probability difference **exactly 0.0**. The run script asserts this and aborts if it
  ever changes; `test_same_seed_reproduces_identical_parameters` asserts it in the suite.
- **The anchor reproduces Day 11 exactly** — 0.6696, fold scores 0.6285 / 0.7159 / 0.6645 —
  from a fresh process and this repo's own venv.
- **Seed spread** on the final fold: 0.6645 / 0.6725 / 0.6785 for seeds 42/43/44, sd 0.0070.
  That is the width of the band inside which I refuse to make claims.
- **Checkpoint round-trip**: `results/anchor_checkpoint.npz` (weights, preprocessing state,
  threshold, config, best epoch, update count) reloaded into a fresh object and scored;
  max probability difference 0.0, and the best-epoch row in the history matches the restored
  model's score to 4 dp.
- **Everything recorded**: environment and versions, dataset hash, fold row ranges and date
  spans, full config for every variant, per-fold metrics, per-epoch histories
  (`results/histories.json`), the seed checks and the sweep.
- Honest limit: bit-identical repeatability holds on this machine with this BLAS and these
  package versions. Another machine may differ in the last bits. The seed band and the
  frozen configs are what make comparisons safe across machines, not the exact floats.

## What I got wrong

This is the section I re-read before trusting the table.

1. **"Adam at lr=1e-2 will lose at least 0.02."** Wrong. It lost nothing, because Adam's
   step is normalised. The high-learning-rate failure appears one optimiser over, with
   momentum at 0.3.
2. **"Batch 32 will beat batch 128 at equal epochs."** Right direction, wrong size: +0.0009.
   The update count more than doubled and the score did not move, which was not my mental
   model of "more updates = better optimisation".
3. **"No shuffling will cost at least 0.01."** It cost 0.0048. Consistent in sign on all
   three folds, too small to claim.
4. **"No early stopping will cost at least 0.01."** It cost 0.0039. Second day in a row that
   I overestimated what early stopping is worth on this configuration.
5. **"Dropout will be slightly worse."** It is slightly better (+0.0040). Inside the band I
   predicted, but with the wrong sign.

Two of the eight expectations behind this run landed with the magnitude I had in mind: the
anchor reproducing Day 11, and the too-low learning rate underfitting exactly as described.
Four came out in the right direction at a fraction of the size. One was inside the band but
pointed the wrong way, and one was flatly falsified — with the failure turning up in a
different optimiser than the one I named. That ratio is why the rule exists, and it is why I
did not put the momentum or dropout row in a headline.

## Assumptions and limitations

Assumptions I am making, stated so they can be attacked:

- The Jul–Sep validation block is representative of the rows the model would meet next.
  If behaviour changed in October, the stopping point and every fold score are optimistic.
- The 0.5 threshold used for the F1 column is a reporting convention, not a tuned operating
  point; threshold selection was Day 11's question and is deliberately not re-opened here.
- Each fold's preprocessing sees only that fold's training rows, but the folds themselves
  are fixed in advance and shared by all variants, so fold noise is common across rows of
  the table rather than independent.
- The label is generated by my own synthetic generator, so the "true" difficulty of the
  task is a property of that generator, not of a real support desk.

Known limitations:

- **Three folds, 1,200-row validation blocks.** The anchor's fold scores range 0.63–0.72,
  so the fold spread (±0.04) is nearly an order of magnitude larger than most of the effects
  measured. Only `D2` and `D6` clear their own delta spread; everything else is "did not
  detect", not "no effect".
- **Seed noise is comparable to the small effects** (sd 0.0070), so a +0.005 row is doubly
  unclaimable: under both fold and seed noise.
- **Early-stopping patience is counted in epochs.** Small batches therefore get many more
  updates before the counter expires. That is a genuine confound in the batch comparison and
  the reason `D10` matters more than `D2`.
- **One-fold learning-rate sweep.** The sweep shapes the story; the three-fold matrix makes
  the claims. They agree here, but the sweep alone would not have been enough.
- **Validation doubles as the stopping signal and the score**, which flatters every fold
  number a little, uniformly.
- **Synthetic data and a self-written generator.** The lesson is about my implementation and
  this generator, not about tabular deep learning in general. Day 11's unregularised ANN was
  level with logistic regression, and I still expect that to be the usual outcome.
- **No test-block number today.** Day 12 is about training behaviour; opening the sealed
  block to rank training knobs would spend it for nothing.

## How the four implementation tasks map

| Task | Where |
|---|---|
| A — define two factors and predict effects | `docs/experiment_plan.md`, written before the run |
| B — change one factor at a time, save configurations/results | `src/experiments.py`, `results/results.json`, `results/experiment_table.csv` |
| C — compare curves, runtime and metrics | the four figures, `results/histories.json`, runtime columns |
| D — say what worked, what did not, what is uncertain | this README, sections above and "Assumptions and limitations" |

## Repository layout

```
Day_12/
├── README.md, DAILY_REPORT.md, requirements.txt, .gitignore
├── data/tickets.csv                     # Day 11 frozen data, same folds
├── docs/experiment_plan.md              # pre-registered hypotheses + deviations
├── docs/study_notes.md                  # 4 h study outputs + viva answers
├── src/data.py, preprocess.py           # carried over from Day 11 unchanged
├── src/nn.py                            # + SGD and momentum next to Adam
├── src/train.py                         # optimiser/batch/shuffle/patience as config,
│                                        # per-epoch curve, update count, gradient norm
├── src/experiments.py                   # matrix, decision rule, lr sweep, seed checks
├── src/run_experiments.py               # one command -> table, plots, JSON, log
├── tests/test_training.py               # 28 tests
├── results/                             # table, JSON, histories, plots, checkpoint, logs
└── evidence/run_output.txt, test_output.txt
```

## Acceptance criteria check

| Criterion | Where to verify |
|---|---|
| Experiments have clear hypotheses | `docs/experiment_plan.md` (pre-run), "What I got wrong" (post-run) |
| Training curves and metrics saved | `results/curves_by_variant.png`, `results/histories.json`, `experiment_table.csv` |
| Overfitting and underfitting interpreted carefully | "Regularisation" section and `gap_vs_epoch.png`: smallest gap = worst score |
| Results reproducible enough to compare | same-seed assertion 0.0, Day 11 anchor match, seed band, checkpoint round-trip |
| Conclusions reflect evidence | rule rejects four nominally-positive rows; only the two effects above noise are called effects |
