# E000098 — Which mother wavelet should a Wav-KAN regression model use? Mexican hat, Morlet, derivative of Gaussian and Shannon on four closed-form formulas

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000098 |
| Techniques | Wav-KAN (wavelet Kolmogorov-Arnold network), mother wavelet ablation, AdamW, selection and confirmation seeds, one-sided Welch on log nRMSE with Holm, independent tuning draws per cell |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered selection and confirmation design on disjoint seeds (0 to 9 select, 10 to 19 with new data confirm), 16 cells with 12 independent tuning trials of 3 seeds each and 20 final seeds: the wavelet choice changes the test nRMSE by a factor of 50 to 90 between the best and the worst wavelet on every formula (Holm p < 1e-12); Shows that the best smooth wavelet depends on the formula: the Mexican hat is best on gauss (0.58 [0.53, 0.63] of the derivative of a Gaussian) and the derivative of a Gaussian on relmom and coulomb (the Mexican hat is 1.68 [1.54, 1.84] and 1.80 [1.63, 1.98] times worse), so the inherited choice is not free; Quantifies the cost of an untested design choice used in four earlier experiments and gives a concrete rule for the next Wav-KAN runs: try the derivative of a Gaussian beside the Mexican hat and do not use the real Morlet (frequency 5) or Shannon wavelets with these ranges / − Criterion A is easy to meet: the real Morlet at frequency 5 and the Shannon wavelet were not tuned (their frequency and form are fixed and the learning-rate ranges were set for the Mexican hat), so the 50 to 90 times gap measures that mismatch, not the best that these wavelets can do; The Mexican hat against derivative of a Gaussian comparison, the informative one, is post-hoc and exploratory (all 20 seeds, uncorrected); on planck the two are equal, so the 'best differs' of criterion B rests partly on a tie; Four smooth closed-form formulas with 2 to 3 inputs, one width (about 4 400 parameters), AdamW and 1 500 full-batch steps; the real datasets, Muon and larger models were not tested |
| Potential benefits | Gives a cheap, evidence-based default for Wav-KAN regression models (try the derivative of a Gaussian beside the Mexican hat, avoid real Morlet and Shannon at fixed settings) and a reason to re-check earlier Wav-KAN conclusions that used the Mexican hat only |
| Processing time | 02:37:53 |
| Conclusion | H1 is supported by the pre-registered rule (criteria A and B both met), but the two criteria are weaker than they look and the informative result is the crossing between two wavelets. A: on all 4 formulas the selected best wavelet has a confirmed test nRMSE 50 to 90 times lower than the selected worst (ratios 0.011 to 0.021, Holm p < 1e-12), because the real Morlet (frequency 5) and the Shannon wavelet fit these smooth formulas much worse than the Mexican hat and the derivative of a Gaussian under hyperparameter ranges tuned for the Mexican hat (Morlet 0.08 to 0.33, Shannon 0.03 to 0.31 against 0.001 to 0.011 nRMSE). B: the selected best wavelet is not the same on all formulas (Mexican hat on gauss and planck, derivative of a Gaussian on relmom and coulomb), and the crossing is not selection noise on the two formulas that matter: on all 20 seeds the Mexican hat is 0.58 [0.53, 0.63] times the derivative of a Gaussian on gauss (better), 1.68 [1.54, 1.84] times on relmom and 1.80 [1.63, 1.98] on coulomb (worse), and equal on planck (0.97 [0.90, 1.05]; post-hoc, uncorrected). So the wavelet inherited by E000003, E000012, E000026-r2 and E000027 (Mexican hat) costs a factor of about 1.7 to 1.9 in nRMSE on two of four formulas and is the best on one. The expectation written before the run was half wrong: criterion A held as expected but B, which I expected to fail because I thought one smooth wavelet would win everywhere, also held. No run diverged (320 final runs). |
| Concluded on | 2026-12-26 |
| Fields that may benefit | kolmogorov-arnold networks, regression |
| Relevance at conclusion | 2.55 |
| Relevance at last commit | 2.55 |
| DOI (Zenodo) | [10.5281/zenodo.25664515](https://doi.org/10.5281/zenodo.25664515) (all versions); v1.0.0: [10.5281/zenodo.25664516](https://doi.org/10.5281/zenodo.25664516) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000098](https://huggingface.co/datasets/Vigomba/experimentsAI-E000098) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.55 · ERS at last commit: 2.55 · Total processing time: 02:37:52 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000098` before the first tuning run.

## 1. Intention and hypothesis

Every Wav-KAN regression model in this repository (E000003, E000012, E000026-r2, E000027) uses the Mexican hat as mother wavelet; the choice was inherited from the original design and never tested. The Wav-KAN paper lists several wavelets [1], a practitioner's guide states that KAN performance is critically influenced by the choice of basis function and finds the best basis to vary with the PDE [2], and a physics-informed study shows that the mother-wavelet frequency changes the convergence of high-frequency components [3]. The searches of 2026-12-25 found no ablation of the mother wavelet in Wav-KAN regression on closed-form formulas. This experiment measures how much the choice matters and whether the best wavelet depends on the formula.

- **Model (as E000026-r2, AdamW arm):** `y_j = sum_i w_ij psi((z_i - t_ij) / s_ij)` with BatchNorm-normalized inputs, learnable amplitude `w`, translation `t` and log-scale per edge; two wavelet layers and a linear output; width chosen so that the parameter count is closest to that of the 64-wide MLP of E000012 (4 367 parameters for 2 inputs, 4 478 for 3).
- **Arms (4 wavelets, `psi(z)`):** `mexhat` (1 - z²) exp(-z²/2); `morlet` real Morlet cos(5z) exp(-z²/2); `dog` the derivative of a Gaussian, -z exp(-z²/2); `shannon` real Shannon sinc(z/2) cos(3πz/2) (normalised sinc). Nothing else changes between arms.
- **Formulas (4, inputs scaled to [-1, 1], target standardized, 5 000 / 1 000 / 5 000 train / validation / test):** `gauss` (2 inputs), `relmom` (2), `coulomb` (3), `planck` (2), as in E000026-r2; the two real datasets are not used.
- **Tuning (equal budget, fixed before the first run):** per (formula, wavelet) 12 random-search trials with independent draws (own random stream), each trial trained with the 3 tuning seeds 1000 to 1002 on the tuning data (data seed 777) with the same 1 500 full-batch steps as the final runs, score = mean validation nRMSE; every arm tunes the same 4 hyperparameters (learning rate [1e-3, 3e-2], weight decay [1e-6, 1e-2], head-initialization multiplier [0.1, 3], 1 - beta2 [1e-3, 0.1], log-uniform).
- **Final runs:** 20 seeds per (formula, wavelet), each with a new data draw (data seed 100 + seed), 1 500 steps, test nRMSE; a non-finite result is scored 10.0 and counted. 16 cells × (36 tuning + 20 final) = 896 runs.
- **Selection and confirmation (fixed now):** seeds 0 to 9 *select* per formula the best and the worst wavelet (lowest and highest geometric-mean test nRMSE); seeds 10 to 19 *confirm* (different data) so that the choice of extremes does not inflate the test. Ratio = geometric mean nRMSE of the selected best / the selected worst on seeds 10 to 19; one-sided Welch on log nRMSE, H0: ratio ≥ 0.8; Holm over the 4 formulas.
- **Criteria and H1:** **A:** H0 is rejected (Holm α = 0.05) on at least 2 of the 4 formulas. **B:** the wavelet selected as best on seeds 0 to 9 is not the same on all four formulas. **H1** is supported if A and B both hold; the two components are always reported separately.
- **Exploratory (uncorrected):** geometric-mean nRMSE of every cell on both seed sets, the Mexican hat against the selected best (is the inherited choice costly?), the optimistic ratio worst/best on the selection seeds, divergences, seconds per run.
- **Expectation written before the run:** the oscillatory wavelets (Morlet with frequency 5, Shannon) are likely to fit smooth formulas worse than the smooth ones (Mexican hat, derivative of Gaussian), so criterion A is likely to hold on several formulas; I expect the derivative of a Gaussian or the Mexican hat to be best on every formula, so criterion B is likely to fail and H1 is likely *not supported* because of it.
- **Disclosure:** before this plan I ran a 200-step speed test of every (formula, wavelet) cell with one untuned configuration and saw its errors (derivative of Gaussian and Mexican hat 0.045 to 0.18, Morlet and Shannon 0.22 to 0.58); that is a single untuned configuration at a fifth of the steps, was used for no decision, and is the basis for the expectation above. The analysis was tested on synthetic data only.
- **Literature (two real searches, 2026-12-25):** the Wav-KAN paper and a physics-informed wavelet-KAN study show that the choice of wavelet and its frequency matters, a practitioner's guide states that the best basis varies with the problem, and none of the snippets shows a per-wavelet ablation of Wav-KAN regression on closed-form formulas.

## 2. Methodology

### 2.1 Data
Four closed-form formulas (`src/data.py`, as E000026-r2): gauss exp(-t²/2s²)/(s√2π) for t in [-2, 2], s in [0.5, 2]; relmom m v/√(1 - v²) for m in [1, 5], v in [0.1, 0.9]; coulomb q1 q2 / r² for q1, q2, r in [1, 5]; planck w³/(exp(w/T) - 1) for w in [0.5, 5], T in [0.5, 3]. Inputs are drawn uniformly, scaled to [-1, 1]; the target is standardized with the training statistics; 5 000 / 1 000 / 5 000 samples; the tuning data uses data seed 777, each final seed a new draw.

### 2.2 Training
Full-batch AdamW, 1 500 steps, cosine schedule to zero, fp32; the loss is the mean squared error of the standardized target; the metric is the test nRMSE (RMSE of the standardized target).

### 2.3 Reproduce
```bash
cd experiments/E000098-wavkan-mother-wavelet
uv sync --frozen && bash scripts/reproduce.sh
```
No download is needed (the formulas are generated).

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 320 final runs (20 seeds in each of 16 cells), 0 diverged; tuned configurations in `configs/best_*.yaml`.

### 3.1 Cell means, confirmatory tests, criteria A and B

Geometric mean test nRMSE per formula and wavelet (selection seeds 0-9 / confirmation seeds 10-19; diverged runs in brackets)

| Formula | mexhat | morlet | dog | shannon |
|---|---|---|---|---|
| gauss | 0.002461 / 0.002444 | 0.1117 / 0.115 | 0.004258 / 0.004227 | 0.03017 / 0.03654 |
| relmom | 0.002412 / 0.002353 | 0.08938 / 0.08177 | 0.001461 / 0.001369 | 0.04423 / 0.04002 |
| coulomb | 0.01016 / 0.0114 | 0.3342 / 0.3343 | 0.005847 / 0.006139 | 0.3097 / 0.2999 |
| planck | 0.001236 / 0.001235 | 0.09789 / 0.1106 | 0.00134 / 0.001204 | 0.041 / 0.04776 |

Confirmatory: selected best / selected worst wavelet on the confirmation seeds (ratio of geometric mean nRMSE; H0: ratio >= 0.8, one-sided Welch on log nRMSE, Holm over 4)

| Formula | selected best | selected worst | ratio (95% CI) | df | p (raw) | p (Holm) | best at least 20% lower? |
|---|---|---|---|---|---|---|---|
| gauss | mexhat | morlet | 0.0213 [0.0174, 0.0259] | 10.5 | 3.548e-13 | 3.548e-13 | yes |
| relmom | dog | morlet | 0.0167 [0.0145, 0.0194] | 17.1 | 4.069e-21 | 1.221e-20 | yes |
| coulomb | dog | morlet | 0.0184 [0.0163, 0.0207] | 11.4 | 1.67e-16 | 3.34e-16 | yes |
| planck | mexhat | morlet | 0.0112 [0.0103, 0.0121] | 17.8 | 7.963e-27 | 3.185e-26 | yes |

Criterion A (at least 2 of 4 formulas with the best at least 20% lower than the worst, confirmed): 4 of 4 -> met
Criterion B (the selected best wavelet differs between formulas): {'gauss': 'mexhat', 'relmom': 'dog', 'coulomb': 'dog', 'planck': 'mexhat'} -> met
H1 (A and B): **supported**

Exploratory (uncorrected): Mexican hat (the wavelet of E000003 to E000026-r2) against the selected best on the confirmation seeds, and the optimistic ratio on the selection seeds

| Formula | Mexican hat / selected best (confirmation) | worst / best on the selection seeds (optimistic) |
|---|---|---|
| gauss | 1 | 45.4 |
| relmom | 1.72 | 61.2 |
| coulomb | 1.86 | 57.2 |
| planck | 1 | 79.2 |


**Reading by the pre-registered rule:** criterion A is met on 4 of 4 formulas (confirmed ratio best / worst 0.011 to 0.021, Holm p < 1e-12) and criterion B is met (the selected best wavelet is the Mexican hat on gauss and planck and the derivative of a Gaussian on relmom and coulomb), so H1 is **supported**. The expectation written before the run was half wrong: criterion A held as expected, but I expected B to fail because I thought a smooth wavelet would win everywhere, and it held.

### 3.2 Exploratory comparisons (uncorrected)
- Morlet (real, frequency 5) and Shannon are far behind: Morlet 0.08 to 0.33 and Shannon 0.03 to 0.31 geometric-mean nRMSE against 0.001 to 0.011 for the Mexican hat and the derivative of a Gaussian; their frequency and form were fixed and not tuned, and the tuning ranges came from the Mexican hat, so criterion A mostly measures that mismatch.
- **Post-hoc (computed after seeing the results, not in `analyze.py`; Welch on log nRMSE, all 20 seeds, uncorrected):** Mexican hat / derivative of a Gaussian nRMSE ratio: gauss 0.58 [0.53, 0.63] (Mexican hat better, p = 2.6e-14), relmom 1.68 [1.54, 1.84] (worse, p = 5.0e-14), coulomb 1.80 [1.63, 1.98] (worse, p = 4.3e-14), planck 0.97 [0.90, 1.05] (tie, p = 0.49); on the confirmation seeds alone the ratios are 0.58, 1.72, 1.86 and 1.03.
- Seconds per final run: Mexican hat 10.6, Morlet 10.3, derivative of a Gaussian 9.1, Shannon 11.7.

#### Exploratory and unexpected findings
- The crossing is real on two of the formulas: the same wavelet is not best everywhere, but the winners are the two smooth wavelets, so a practitioner can pick between two candidates rather than four.
- On planck the selected best (Mexican hat on seeds 0 to 9) is not better than the derivative of a Gaussian on all seeds (tie), so the 'best differs' of criterion B rests on gauss against relmom and coulomb.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 20 final seeds vary the initialization and, for every seed, a new random draw of the inputs and of the train / validation / test split (new data per seed); the tuning seeds vary the initialization only, on the one tuning data set (data seed 777), so the tuned hyperparameters are fit to that draw. The selection seeds (0 to 9) and the confirmation seeds (10 to 19) are disjoint.
- **Tuning.** Every (formula, wavelet) cell has its own 12 independent random-search trials with 3 tuning seeds, so the budget is equal; with 12 trials the tuned optimum is noisy and a wavelet that needs a different learning-rate range (Morlet at frequency 5, Shannon) may be disadvantaged by the shared ranges; the ranges were taken from E000026-r2, tuned for the Mexican hat.
- **Wavelet parameters.** The Morlet frequency (5) and the Shannon form (sinc(z/2) cos(3πz/2)) are fixed, not tuned; the initial translations are the same for every wavelet, so a wavelet with a different support is at a different place of its own scale.
- **Selection and confirmation.** The best and worst wavelet are chosen on seeds 0 to 9 and confirmed on seeds 10 to 19, which removes the winner's curse of the test but means the extremes may not be the true extremes; the optimistic ratio on the selection seeds is reported as exploratory.
- **Multiple comparisons.** Holm over 4 formulas for criterion A; criterion B is a descriptive property of the selection; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Four smooth closed-form formulas with 2 to 3 inputs, one width, AdamW, 1 500 full-batch steps, four mother wavelets; the real tabular datasets, Muon and larger models are not tested.
- **Results-time caveats.** Criterion A is satisfied mainly because two wavelets were not tuned (fixed Morlet frequency and Shannon form, ranges set for the Mexican hat); the informative Mexican hat against derivative of a Gaussian comparison is post-hoc and uncorrected, and a tie on planck; four synthetic formulas, one width, one optimizer.

### 3.5 Findings registered
- **F-179 (positive):** the wavelet changes the nRMSE by 50 to 90 times between best and worst on all four formulas (confirmed, Holm p < 1e-12).
- **F-180 (positive):** the best smooth wavelet depends on the formula (Mexican hat on gauss, derivative of a Gaussian on relmom and coulomb, tie on planck); the inherited Mexican hat costs 1.7 to 1.9 times on two formulas (post-hoc).
- **F-181 (null):** my expectation that one wavelet would win on every formula (criterion B to fail) was wrong, with the planck tie as caveat.

## 4. Paper draft

**Abstract.** Every Wav-KAN regression model in this repository used the Mexican hat as mother wavelet without testing it. We trained a two-layer Wav-KAN of about 4 400 parameters with four wavelets (Mexican hat, real Morlet at frequency 5, derivative of a Gaussian, real Shannon) on four closed-form formulas, tuning each of the 16 cells with 12 independent trials of 3 tuning seeds, and using 10 seeds to select the best and worst wavelet per formula and 10 new-data seeds to confirm. The pre-registered claim is supported: on all four formulas the best wavelet has a 50 to 90 times lower test nRMSE than the worst (Holm p < 1e-12; Morlet and Shannon are far worse, partly because their settings were not tuned), and the best wavelet is not the same on all formulas: the Mexican hat is best on two (gauss 0.58 [0.53, 0.63] of the derivative of a Gaussian) and the derivative of a Gaussian on two (the Mexican hat is 1.68 and 1.80 times worse), with a tie on planck. The Mexican hat used by earlier experiments therefore costs a factor 1.7 to 1.9 on half of the formulas. Scope is four smooth formulas, one width and one optimizer.

**Discussion.** The mother wavelet is not a neutral choice in Wav-KAN regression: poorly matched wavelets are 50 to 90 times worse, and even between the two good ones the best differs by formula by a factor of 1.7 to 1.9. The earlier Wav-KAN experiments of this repository used the Mexican hat only, so their comparisons against MLPs may have understated Wav-KAN on relmom and coulomb (not tested here). The pre-registered criteria are weak because two of the wavelets were not tuned; the post-hoc comparison between the two smooth wavelets is the useful part.

**Conclusion.** The pre-registered claim is supported (A on 4 of 4 formulas, B met); the Mexican hat inherited by earlier experiments is best on one formula, tied on one and 1.7 to 1.9 times worse than the derivative of a Gaussian on two.

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a systematic ablation of a known design choice in a setting where the searches found none, scored 2.0; E: anchor 3 is |d| >= 0.5 with p < 0.05 and anchor 5 needs 10 seeds and 2+ datasets; 20 seeds, 4 formulas and an enormous effect but untuned Morlet and Shannon settings, synthetic formulas and a post-hoc informative comparison, scored 3.5; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a 1.7 to 1.9 times gain on toy formulas with an actionable rule, scored 2.0; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.0 + 0.25·3.5 + 0.15·3.0 + 0.10·1.25 + 0.15·2.0 + 0.10·3.0 = 0.500 + 0.875 + 0.450 + 0.125 + 0.300 + 0.300 = 2.550. ERS = **2.55** (N 2.0, E 3.5, R 3.0, T 1.25, A 2.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-26 searches (snippet-level) found the Wav-KAN paper, a physics-informed wavelet-KAN study and a practitioner's guide that say the basis matters, but no ablation of the mother wavelet in Wav-KAN regression on closed-form formulas: a known design question tested systematically in a new setting. |
| E evidence | 3.5 | The pre-registered claim is supported with 20 seeds in 16 cells and a selection and confirmation design on disjoint seeds; the effect is very large (ratios 0.011 to 0.021, Holm p < 1e-12) and the Mexican hat against derivative of a Gaussian crossing is consistent over 20 seeds (1.68 and 1.80 times; post-hoc); but four synthetic formulas, one width and untuned Morlet and Shannon settings limit the claim. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit daa7f87); one-command script; synthetic data generated in code, no download; 02:37:52 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on closed-form toy formulas; no application. |
| A applicability | 2.0 | Practical guidance for Wav-KAN regression: try the derivative of a Gaussian beside the Mexican hat (the inherited choice costs 1.7 to 1.9 times in nRMSE on two of four formulas) and avoid the real Morlet at frequency 5 and the Shannon wavelet at fixed settings; a gain of that size is on toy formulas only. |
| C timeliness | 3.0 | Kolmogorov-Arnold networks and their basis-function variants are an active topic in the 2026 papers returned by the searches. |

Search queries: "Wav-KAN wavelet Kolmogorov-Arnold network choice of mother wavelet Mexican hat Morlet DoG Shannon comparison regression accuracy"; "learnable wavelet basis function choice ablation KAN function fitting closed-form physics formulas symbolic regression benchmark wavelet type effect".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-26: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000089 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.23 |
| E000090 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.80 |
| E000091 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.68 |
| E000094 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.55 |
| E000096 | 3.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.5 | 2.65 |
| **E000098 (this)** | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.55 |

- WARN: R: sentence identical to E000089: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Wav-KAN: Wavelet Kolmogorov-Arnold Networks (arXiv:2405.12832).
2. A Practitioner's Guide to Kolmogorov-Arnold Networks (arXiv:2510.25781).
3. Wavelet-based KANs in a physics-informed setting (arXiv:2502.00280).
4. E000003, E000012, E000026-r2 (this repository), parents.
