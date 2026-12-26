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
