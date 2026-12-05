#!/usr/bin/env python3
"""Step 2: statistics, tables and figures from out/per_ply.csv (no engine needed).

Usage:
  python analyze.py --in out/ [--chesscom chesscom_labels.csv] [--audit-filled audit_filled.csv]
Outputs (in <in>/):  results.json, tables/*.md, figures/*.png, audit_sheet.csv
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from framework import classify_loss

CLASSES = ["Good", "Neutral", "Inaccuracy", "Mistake", "Blunder"]
ERR = ["Inaccuracy", "Mistake", "Blunder"]
LICH = ["OK", "Inaccuracy", "Mistake", "Blunder"]


def md_table(df, floatfmt="{:.2f}"):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def cohen_kappa(a, b, cats, weights=None):
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    if n == 0:
        return float("nan")
    w = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            w[i, j] = 0 if i == j else (1 if weights is None else abs(i - j) / (k - 1))
    exp = np.outer(m.sum(1), m.sum(0)) / n
    den = (w * exp).sum()
    return float(1 - (w * m).sum() / den) if den else float("nan")


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def paired_wilcoxon(x, y, seed, n_boot=2000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    nz = d != 0
    res = dict(n_pairs=int(len(d)), n_nonzero=int(nz.sum()))
    if nz.sum() < 10:
        return {**res, "W_plus": float("nan"), "W_minus": float("nan"), "p": float("nan"),
                "rank_biserial": float("nan"), "median_diff": float(np.median(d)), "ci_low": float("nan"), "ci_high": float("nan")}
    ranks = stats.rankdata(np.abs(d[nz]))
    wp, wm = float(ranks[d[nz] > 0].sum()), float(ranks[d[nz] < 0].sum())
    p = float(stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(d, size=len(d), replace=True)) for _ in range(n_boot)]
    return {**res, "W_plus": wp, "W_minus": wm, "p": p, "rank_biserial": (wp - wm) / (wp + wm),
            "median_diff": float(np.median(d)), "ci_low": float(np.percentile(meds, 2.5)),
            "ci_high": float(np.percentile(meds, 97.5))}


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="d", default="out")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--chesscom", default="")
    ap.add_argument("--audit-filled", default="")
    ap.add_argument("--case-game", default="")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    seed = cfg["random_seed"]
    df = pd.read_csv(os.path.join(a.d, "per_ply.csv"), keep_default_na=False)
    man = json.load(open(os.path.join(a.d, "run_manifest.json")))
    os.makedirs(os.path.join(a.d, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.d, "figures"), exist_ok=True)
    T, R = {}, {}

    # ---- labels (recomputed so thresholds can be changed in config.json without re-running the engine)
    df["label_cp"] = [classify_loss(v, cfg["cp_thresholds"]) for v in df["loss_cp"]]
    df["label_wp"] = [classify_loss(v, cfg["wp_thresholds"]) for v in df["loss_wp"]]
    df["label_mat"] = [classify_loss(v, cfg["cp_thresholds"]) for v in df["loss_material"]]
    n_games, n_plies = df["game_id"].nunique(), len(df)
    R.update(N_GAMES=n_games, N_PLIES=n_plies, SF_NAME=man["engine"], DEPTH1=cfg["depth_primary"],
             DEPTH2=cfg.get("depth_secondary", ""), THREADS=cfg["threads"], HASH_MB=cfg["hash_mb"],
             MEAN_SEC=f'{man["mean_seconds_per_game"]:.1f}', MEDIAN_SEC=f'{man["median_seconds_per_game"]:.1f}',
             HARDWARE=man.get("hardware", ""), PYCHESS=man["python_chess"])
    det = man.get("determinism_check")
    R.update(MATE_CP=cfg["mate_cp"], QDEPTH=cfg["qsearch_depth"], PV_PLIES=cfg["pv_plies"],
             SAC_CP=cfg["sacrifice_material_cp"], EXPL_CP=cfg["explain_material_cp"], BOOT=2000)
    R["DETERMINISM"] = f'{det["identical"]}/{det["games_checked"]}' if det else "not run"

    # ---- benchmark composition
    elo = pd.to_numeric(df[["white_elo", "black_elo"]].stack(), errors="coerce").groupby(level=0).mean()
    df["avg_elo"] = elo.reindex(df.index)
    g = df.groupby("game_id").agg(plies=("ply", "max"), avg_elo=("avg_elo", "mean"))
    bands = pd.cut(g["avg_elo"], [0, 1600, 2000, 2400, 5000], labels=["<1600", "1600-1999", "2000-2399", ">=2400"])
    comp = bands.value_counts(sort=False).rename_axis("Mean rating band").reset_index(name="Games")
    comp.loc[len(comp)] = ["Unrated / missing", int(g["avg_elo"].isna().sum())]
    T["composition"] = md_table(comp)
    R["MEDIAN_PLIES"] = int(g["plies"].median())

    # ---- class distributions by classifier
    dist = pd.DataFrame({"Class": CLASSES,
                         "Material-only fallback": [int((df.label_mat == c).sum()) for c in CLASSES],
                         "Stockfish, fixed cp thresholds": [int((df.label_cp == c).sum()) for c in CLASSES],
                         "Stockfish, win-probability thresholds": [int((df.label_wp == c).sum()) for c in CLASSES]})
    tot = pd.DataFrame([["Total plies", n_plies, n_plies, n_plies]], columns=dist.columns)
    T["class_distribution"] = md_table(pd.concat([dist, tot]))
    err_rate = {k: 100 * df[k].isin(ERR).mean() for k in ("label_mat", "label_cp", "label_wp")}
    R.update(ERR_RATE_MAT=f'{err_rate["label_mat"]:.1f}', ERR_RATE_CP=f'{err_rate["label_cp"]:.1f}',
             ERR_RATE_WP=f'{err_rate["label_wp"]:.1f}')
    summ = pd.DataFrame({
        "Evaluator": ["Material-only", f"Stockfish d={cfg['depth_primary']}"],
        "Mean loss (cp)": [df.loss_material.mean(), df.loss_cp.mean()],
        "Median loss (cp)": [df.loss_material.median(), df.loss_cp.median()],
        "95th percentile (cp)": [df.loss_material.quantile(.95), df.loss_cp.quantile(.95)]})
    T["loss_summary"] = md_table(summ)

    # ---- paired Wilcoxon tests (Holm-corrected)
    tests = {"T1_material_vs_engine_plies": paired_wilcoxon(df.loss_cp, df.loss_material, seed)}
    gm = df.groupby("game_id")[["loss_cp", "loss_material"]].mean()
    tests["T2_material_vs_engine_games"] = paired_wilcoxon(gm.loss_cp, gm.loss_material, seed)
    if "loss_cp_d2" in df:
        tests["T3_depth_sensitivity_plies"] = paired_wilcoxon(df.loss_cp, df.loss_cp_d2, seed)
    adj = holm([t["p"] for t in tests.values() if not np.isnan(t["p"])])
    it = iter(adj)
    rows = []
    for name, t in tests.items():
        t["p_holm"] = next(it) if not np.isnan(t["p"]) else float("nan")
        rows.append([{"T1_material_vs_engine_plies": "T1: engine vs fallback loss (per ply)", "T2_material_vs_engine_games": "T2: engine vs fallback loss (per-game mean)", "T3_depth_sensitivity_plies": "T3: primary vs secondary depth (per ply)"}.get(name, name), t["n_pairs"], t["n_nonzero"], f'{t["W_plus"]:.0f}', f'{t["W_minus"]:.0f}',
                     fmt_p(t["p"]) if not np.isnan(t["p"]) else "n/a",
                     fmt_p(t["p_holm"]) if not np.isnan(t["p_holm"]) else "n/a",
                     f'{t["rank_biserial"]:.2f}', f'{t["median_diff"]:.1f} [{t["ci_low"]:.1f}, {t["ci_high"]:.1f}]'])
    T["wilcoxon"] = md_table(pd.DataFrame(rows, columns=["Test", "n pairs", "n non-zero", "W+", "W-", "p", "p (Holm)",
                                                         "Rank-biserial r", "Median diff. [95% CI] (cp)"]))
    R["WILCOXON"] = tests
    t1 = tests["T1_material_vs_engine_plies"]
    R.update(W1_N=t1["n_pairs"], W1_NZ=t1["n_nonzero"], W1_P=fmt_p(t1["p_holm"]) if not np.isnan(t1["p_holm"]) else "n/a",
             W1_R=f'{t1["rank_biserial"]:.2f}', W1_MED=f'{t1["median_diff"]:.1f}')
    t2 = tests["T2_material_vs_engine_games"]
    R.update(W2_N=t2["n_pairs"], W2_P=fmt_p(t2["p_holm"]) if not np.isnan(t2["p_holm"]) else "n/a",
             W2_R=f'{t2["rank_biserial"]:.2f}')
    if "T3_depth_sensitivity_plies" in tests:
        t3 = tests["T3_depth_sensitivity_plies"]
        R.update(W3_P=fmt_p(t3["p_holm"]) if not np.isnan(t3["p_holm"]) else "n/a", W3_R=f'{t3["rank_biserial"]:.2f}')

    # ---- sacrifices / false blunders of the fallback (reviewer 2)
    fb = df[df.label_mat == "Blunder"]
    false_b = fb[fb.label_wp.isin(["Good", "Neutral"])]
    R.update(N_FALLBACK_BLUNDERS=len(fb), N_FALLBACK_FALSE=len(false_b),
             PCT_FALLBACK_FALSE=f"{100 * len(false_b) / len(fb):.1f}" if len(fb) else "n/a")
    sac = df[df.cause.isin(["SACRIFICE_HOLDS", "SACRIFICE_MATE"])]
    R.update(N_SACRIFICES=len(sac), N_SACRIFICE_MATE=int((df.cause == "SACRIFICE_MATE").sum()))

    # ---- non-linearity of fixed cp thresholds (reviewer 2)
    df["eval_before_mover"] = np.where(df.mover == "W", df.eval_before_white, -df.eval_before_white)
    cp_blun = df[df.label_cp == "Blunder"]
    decided = cp_blun[cp_blun.eval_before_mover >= 500]
    cp_free = df[(df.label_cp.isin(["Good", "Neutral"])) & (df.label_wp.isin(ERR)) & (df.eval_before_mover.abs() < 150)]
    R.update(N_CP_BLUNDERS=len(cp_blun), N_CP_BLUNDER_DECIDED=len(decided),
             N_CP_MISSED_EQUAL=len(cp_free))
    rank = {c: i for i, c in enumerate(CLASSES)}
    f_cp, f_wp = df.label_cp.isin(ERR), df.label_wp.isin(ERR)
    R.update(N_CP_FLAGGED=int(f_cp.sum()), N_CP_ONLY=int((f_cp & ~f_wp).sum()), N_WP_ONLY=int((~f_cp & f_wp).sum()),
             N_UPGRADED=int((df.label_wp.map(rank) > df.label_cp.map(rank)).sum()),
             N_CP_BLUNDER_KEPT=int(((df.label_cp == "Blunder") & (df.label_wp == "Blunder")).sum()))
    conf = pd.crosstab(df.label_cp, df.label_wp).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    conf.insert(0, "cp \\ win-prob", conf.index)
    T["cp_vs_wp"] = md_table(conf.reset_index(drop=True))
    R["KAPPA_CP_WP"] = f'{cohen_kappa(df.label_cp, df.label_wp, CLASSES, "linear"):.2f}'

    # ---- agreement with Lichess server labels (games that carry annotations)
    def to_lich(lbl):
        return lbl if lbl in ERR else "OK"
    ly = df[df.lichess_analysed == 1].copy()
    R["N_LICHESS_PLIES"] = len(ly)
    if len(ly):
        ly["lab_lichess"] = ly.lichess_label.map(lambda v: v if v in ERR else "OK")
        rows = []
        for name, col in [("Material-only fallback", "label_mat"), ("Stockfish + fixed cp thresholds", "label_cp"),
                          ("Stockfish + win-probability thresholds", "label_wp")]:
            mine = ly[col].map(to_lich)
            agree = 100 * (mine == ly.lab_lichess).mean()
            rows.append([name, agree, cohen_kappa(mine, ly.lab_lichess, LICH), cohen_kappa(mine, ly.lab_lichess, LICH, "linear")])
        T["lichess_agreement"] = md_table(pd.DataFrame(rows, columns=["Classifier", "Exact agreement (%)", "Cohen kappa", "Linear-weighted kappa"]))
        R["KAPPA_WP_LICHESS"] = f"{rows[2][2]:.2f}"; R["KAPPA_CP_LICHESS"] = f"{rows[1][2]:.2f}"; R["KAPPA_MAT_LICHESS"] = f"{rows[0][2]:.2f}"
        R["AGREE_WP_LICHESS"] = f"{rows[2][1]:.1f}"
        cm = pd.crosstab(ly.label_wp.map(to_lich), ly.lab_lichess).reindex(index=LICH, columns=LICH, fill_value=0)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(cm.values, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(cm.values[i, j]), ha="center", va="center", fontsize=8)
        ax.set_xticks(range(4)); ax.set_xticklabels(LICH, rotation=30); ax.set_yticks(range(4)); ax.set_yticklabels(LICH)
        ax.set_xlabel("Lichess server label"); ax.set_ylabel("Proposed framework (win-prob.)")
        fig.tight_layout(); fig.savefig(os.path.join(a.d, "figures", "fig_lichess_confusion.png"), dpi=200); plt.close(fig)
    if a.chesscom and os.path.exists(a.chesscom):
        cc = pd.read_csv(a.chesscom, keep_default_na=False)
        mg = df.merge(cc, on=["game_id", "ply"], how="inner", suffixes=("", "_cc"))
        mine = mg.label_wp.map(to_lich); theirs = mg["label"].map(to_lich)
        R["N_CHESSCOM_PLIES"] = len(mg)
        R["KAPPA_WP_CHESSCOM"] = f"{cohen_kappa(mine, theirs, LICH):.2f}"
        R["AGREE_WP_CHESSCOM"] = f"{100 * (mine == theirs).mean():.1f}"

    # ---- explanation coverage + audit sample
    fl = df[df.label_wp.isin(ERR)]
    cov = fl.groupby("cause").size().rename("Flagged moves").reset_index()
    cov["Share (%)"] = 100 * cov["Flagged moves"] / max(1, len(fl))
    T["explanation_causes"] = md_table(cov.sort_values("Flagged moves", ascending=False))
    R["N_FLAGGED"] = len(fl)
    R["EXPL_COVERAGE"] = f'{100 * (fl.cause != "UNEXPLAINED").mean():.1f}' if len(fl) else "n/a"
    n_aud = min(cfg["audit_sample_size"], len(fl))
    if n_aud:
        aud = fl.sample(n=n_aud, random_state=seed)[["game_id", "ply", "san", "label_wp", "explanation", "pv_after_san"]].copy()
        aud["auditor1_correct"] = ""; aud["auditor2_correct"] = ""; aud["comment"] = ""
        aud.to_csv(os.path.join(a.d, "audit_sheet.csv"), index=False)
    R["N_AUDIT"] = n_aud
    if a.audit_filled and os.path.exists(a.audit_filled):
        af = pd.read_csv(a.audit_filled)
        a1, a2 = af.auditor1_correct.astype(int), af.auditor2_correct.astype(int)
        R["AUDIT_ACC_1"] = f"{100 * a1.mean():.1f}"; R["AUDIT_ACC_2"] = f"{100 * a2.mean():.1f}"
        R["AUDIT_KAPPA"] = f"{cohen_kappa(a1.map({0: 'no', 1: 'yes'}), a2.map({0: 'no', 1: 'yes'}), ['no', 'yes']):.2f}"

    # ---- figures
    case = a.case_game or df.groupby("game_id").size().idxmax()
    cg = df[df.game_id == case]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(cg.ply, cg.eval_after_white.clip(-1000, 1000), marker="o", ms=3, lw=1, label="Stockfish")
    ax.plot(cg.ply, 100 * cg.material_delta_mover.where(cg.mover == "W", -cg.material_delta_mover).cumsum() / 100,
            lw=1, ls="--", label="Material-only (cumulative)")
    for lab, col in (("Mistake", "orange"), ("Blunder", "red")):
        s = cg[cg.label_wp == lab]
        ax.scatter(s.ply, s.eval_after_white.clip(-1000, 1000), c=col, s=40, zorder=5, label=lab)
    ax.axhline(0, c="grey", lw=.7); ax.set_xlabel("Ply"); ax.set_ylabel("Evaluation (cp, White's view)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(a.d, "figures", "fig_case_curve.png"), dpi=200); plt.close(fig)
    R["CASE_GAME"] = case
    cd = pd.DataFrame({"Class": CLASSES,
                       "Fallback (quiescence material)": [int((cg.label_mat == c).sum()) for c in CLASSES],
                       "Stockfish, fixed cp": [int((cg.label_cp == c).sum()) for c in CLASSES],
                       "Stockfish, win-probability": [int((cg.label_wp == c).sum()) for c in CLASSES]})
    T["case_distribution"] = md_table(pd.concat([cd, pd.DataFrame([["Total plies", len(cg), len(cg), len(cg)]], columns=cd.columns)]))
    R["CASE_PLIES"] = len(cg)
    top = cg.sort_values("loss_wp", ascending=False).head(3)[["ply", "san", "label_wp", "loss_wp", "explanation"]]
    T["case_top_moves"] = md_table(top, "{:.1f}")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    bins = np.linspace(0, 400, 41)
    ax.hist(df.loss_cp.clip(upper=400), bins=bins, alpha=.7, label="Stockfish")
    ax.hist(df.loss_material.clip(upper=400), bins=bins, alpha=.5, label="Material-only")
    ax.set_yscale("log"); ax.set_xlabel("Per-move centipawn loss (clipped at 400)"); ax.set_ylabel("Moves (log)")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(a.d, "figures", "fig_loss_hist.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.scatter(df.loss_cp.clip(upper=500), df.loss_wp, s=4, alpha=.3, c=np.where(df.eval_before_mover >= 500, "tab:red", "tab:blue"))
    ax.set_xlabel("Centipawn loss (clipped at 500)"); ax.set_ylabel("Win-probability loss (points)")
    ax.set_title("Same centipawn loss, different impact\n(red: mover already >= +500 cp)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.d, "figures", "fig_cp_vs_wp.png"), dpi=200); plt.close(fig)

    for k, v in T.items():
        open(os.path.join(a.d, "tables", f"{k}.md"), "w").write(v + "\n")
    json.dump({"tokens": R, "tables": T}, open(os.path.join(a.d, "results.json"), "w"), indent=2, default=str)
    print("wrote results.json, tables/, figures/")


if __name__ == "__main__":
    main()
