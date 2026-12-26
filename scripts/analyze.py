"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: test nRMSE (RMSE of the standardized target); a diverged run is scored 10.0 (as in E000026-r2) and counted.
Per formula: seeds 0-9 SELECT the best and the worst of the four wavelets (lowest and highest geometric mean test nRMSE); seeds 10-19 CONFIRM
(new data draw per seed): ratio = geometric mean nRMSE of the selected best / the selected worst; one-sided Welch on log nRMSE, H0: ratio >= 0.8 (the best is not at least 20% lower than the worst),
Holm over the 4 formulas.
  Criterion A: H0 rejected (Holm alpha 0.05) on at least 2 of the 4 formulas.
  Criterion B: the best wavelet selected on seeds 0-9 is not the same on all four formulas.
H1 = A and B. Components are always reported separately.
Exploratory (uncorrected): geometric mean nRMSE of every (formula, wavelet) on selection and confirmation seeds, rank of the Mexican hat, ratio worst/best on the selection seeds (optimistic),
the confirmation ratio of Mexican hat against the selected best, divergences."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TASKS = ["gauss", "relmom", "coulomb", "planck"]
ARMS = ["mexhat", "morlet", "dog", "shannon"]
SEL, CONF = range(0, 10), range(10, 20)
MARGIN, ALPHA = 0.8, 0.05


def load(task, arm, seeds, key="test_nrmse"):
    out = []
    for s in seeds:
        p = RES / "final" / f"{task}_{arm}_seed{s}.json"
        out.append(json.loads(p.read_text(encoding="utf-8"))[key])
    return np.array(out, dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def gm(x):
    return float(np.exp(np.log(x).mean()))


def ratio_test(a, b, margin):
    """a over b on log nRMSE; one-sided Welch, H0: ratio >= margin. Returns ratio, 95% CI, df, p."""
    la, lb = np.log(a), np.log(b)
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    d = la.mean() - lb.mean(); t = (d - math.log(margin)) / se; tc = stats.t.ppf(0.975, df)
    return math.exp(d), (math.exp(d - tc * se), math.exp(d + tc * se)), df, float(stats.t.cdf(t, df))


def main():
    out = {"tasks": {}}
    L = ["Geometric mean test nRMSE per formula and wavelet (selection seeds 0-9 / confirmation seeds 10-19; diverged runs in brackets)", "",
         "| Formula | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    sel_best, sel_worst, pvals = {}, {}, []
    for t in TASKS:
        cells = []
        s_gm = {a: gm(load(t, a, SEL)) for a in ARMS}
        c_gm = {a: gm(load(t, a, CONF)) for a in ARMS}
        dv = {a: int((load(t, a, list(SEL) + list(CONF), "diverged") > 0).sum()) for a in ARMS}
        for a in ARMS:
            cells.append(f"{s_gm[a]:.4g} / {c_gm[a]:.4g}" + (f" [{dv[a]} div.]" if dv[a] else ""))
        L.append(f"| {t} | " + " | ".join(cells) + " |")
        sel_best[t] = min(s_gm, key=s_gm.get); sel_worst[t] = max(s_gm, key=s_gm.get)
        r, ci, df, p = ratio_test(load(t, sel_best[t], CONF), load(t, sel_worst[t], CONF), MARGIN)
        pvals.append(p)
        out["tasks"][t] = {"best": sel_best[t], "worst": sel_worst[t], "selection_gm": s_gm, "confirmation_gm": c_gm, "confirm_ratio": r, "ci95": list(ci), "df": df, "p_raw": p,
                           "selection_ratio_worst_over_best": s_gm[sel_worst[t]] / s_gm[sel_best[t]], "diverged": dv}
    adj = holm(pvals)
    L += ["", "Confirmatory: selected best / selected worst wavelet on the confirmation seeds (ratio of geometric mean nRMSE; H0: ratio >= 0.8, one-sided Welch on log nRMSE, Holm over 4)", "",
          "| Formula | selected best | selected worst | ratio (95% CI) | df | p (raw) | p (Holm) | best at least 20% lower? |", "|---|---|---|---|---|---|---|---|"]
    nrej = 0
    for t, ph in zip(TASKS, adj):
        o = out["tasks"][t]; ok = ph < ALPHA; nrej += ok; o["p_holm"] = float(ph); o["rejected"] = bool(ok)
        L.append(f"| {t} | {o['best']} | {o['worst']} | {o['confirm_ratio']:.3g} [{o['ci95'][0]:.3g}, {o['ci95'][1]:.3g}] | {o['df']:.1f} | {o['p_raw']:.4g} | {ph:.4g} | {'yes' if ok else 'not shown'} |")
    A = nrej >= 2; B = len(set(sel_best.values())) > 1
    out.update(criterion_A=bool(A), criterion_B=bool(B), n_rejected=int(nrej), H1=bool(A and B), best_by_task=sel_best)
    L += ["", f"Criterion A (at least 2 of 4 formulas with the best at least 20% lower than the worst, confirmed): {nrej} of 4 -> {'met' if A else 'not met'}",
          f"Criterion B (the selected best wavelet differs between formulas): {sel_best} -> {'met' if B else 'not met'}",
          "H1 (A and B): " + ("**supported**" if A and B else "**not supported**"), "",
          "Exploratory (uncorrected): Mexican hat (the wavelet of E000003 to E000026-r2) against the selected best on the confirmation seeds, and the optimistic ratio on the selection seeds", "",
          "| Formula | Mexican hat / selected best (confirmation) | worst / best on the selection seeds (optimistic) |", "|---|---|---|"]
    for t in TASKS:
        o = out["tasks"][t]
        L.append(f"| {t} | {o['confirmation_gm']['mexhat'] / o['confirmation_gm'][o['best']]:.3g} | {o['selection_ratio_worst_over_best']:.3g} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
