"""Render results/metrics.json into a static dashboard (docs/index.html) with Matplotlib/Seaborn.

    python -m gridhmm dashboard

Each figure is drawn twice, for a light and a dark page, and the HTML picks one with
prefers-color-scheme. Every chart has a table with the same numbers underneath it, so no value
depends on colour alone.
"""

from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

from gridhmm.detect import run_lengths  # noqa: E402

THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
        "axis": "#c2c2c2", "series": ["#257de0", "#f47230", "#00b894", "#f2a600"],
        "seq": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
        "ordinal": ["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"],
        "neutral": "#9c9c9c", "shade": "#efefef",
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
        "axis": "#474747", "series": ["#338ced", "#e76624", "#00a888", "#d28e05"],
        "seq": ["#1f2b3a", "#0f4a96", "#1b64be", "#519ced", "#b6d5f8"],
        "ordinal": ["#1757ac", "#2370cd", "#338ced", "#519ced", "#84b9f3", "#b6d5f8"],
        "neutral": "#666666", "shade": "#2a2a2a",
    },
}

# Colour follows the detector, in this fixed order, everywhere on the page.
DETECTORS = ["HMM", "seasonal z-score", "z-score", "stuck sensor"]
MARKERS = {"HMM": "o", "seasonal z-score": "s", "z-score": "^", "stuck sensor": "D"}
ATTACK_LABEL = {"spike": "Spike", "level_shift": "Level shift", "freeze": "Freeze",
                "replay": "Replay"}
ATTACK_MARKER = {"spike": "^", "level_shift": "s", "freeze": "D", "replay": "P"}


def _style(t: dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["ink"],
        "axes.labelcolor": t["ink2"], "axes.edgecolor": t["axis"],
        "xtick.color": t["ink2"], "ytick.color": t["ink2"], "axes.grid": True,
        "grid.color": t["grid"], "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": t["ink"],
        "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
        "axes.axisbelow": True,
    })


def _color(t: dict, detector: str) -> str:
    return t["series"][DETECTORS.index(detector)]


def _seq_cmap(t: dict):
    return LinearSegmentedColormap.from_list("seq", t["seq"])


# --------------------------------------------------------------------------- figures
def fig_timeline(r: dict, t: dict):
    tl = r["timeline"]
    dates = pd.to_datetime(tl["dates"])
    score = np.array(tl["score"])
    attacked = np.array(tl["attacked"])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    clean = ~attacked
    ax.scatter(dates[clean], score[clean], s=46, facecolors="none", edgecolors=t["neutral"],
               linewidths=1.6, label="Clean day", zorder=3)
    for kind, marker in ATTACK_MARKER.items():
        sel = attacked & (np.array(tl["attack"]) == kind)
        if sel.any():
            ax.scatter(dates[sel], score[sel], s=58, marker=marker, color=t["series"][0],
                       edgecolors=t["surface"], linewidths=1.5, zorder=4,
                       label=f"Attacked: {ATTACK_LABEL[kind].lower()}")
    cap = max(score)
    if np.isclose(score, cap).sum() > 1:
        ax.annotate("stuck-sensor alarms (off the scale)", (dates[-1], cap), xytext=(0, 8),
                    textcoords="offset points", ha="right", color=t["ink2"], fontsize=8.5)
        ax.set_ylim(top=cap * 1.1)
    ax.axhline(tl["threshold"], color=t["ink2"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate("alarm threshold", (dates[0], tl["threshold"]), xytext=(2, 4),
                textcoords="offset points", color=t["ink2"], fontsize=8.5)
    ax.set_ylabel("Day anomaly score")
    ax.set_title("Each 2009 test Friday: injected attacks vs. what the detector flagged")
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.14), fontsize=8.5,
              handletextpad=0.3, columnspacing=1.2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def fig_confusion(r: dict, t: dict):
    tl = r["timeline"]
    y, f = np.array(tl["attacked"]), np.array(tl["flagged"])
    m = np.array([[np.sum(~y & ~f), np.sum(~y & f)], [np.sum(y & ~f), np.sum(y & f)]])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    sns.heatmap(m, annot=True, fmt="d", cmap=_seq_cmap(t), cbar=False, ax=ax, linewidths=2,
                linecolor=t["surface"], annot_kws={"fontsize": 13, "fontweight": "bold"},
                xticklabels=["Not flagged", "Flagged"], yticklabels=["Clean", "Attacked"])
    for txt, val in zip(ax.texts, m.ravel(), strict=True):
        txt.set_color("#ffffff" if val > m.max() * 0.5 else "#191919")
    ax.set_title("Days, this trial")
    ax.tick_params(length=0)
    ax.grid(False)
    fig.tight_layout()
    return fig


def fig_case(r: dict, t: dict, kind: str):
    c = r["case_study"][kind]
    raw = np.array(c["attacked_raw"])
    clean = np.array(c["clean_raw"])
    lab = np.array(c["label"])
    idx = np.arange(len(lab))
    ticks = idx[::30]
    tick_labels = [c["minutes"][i] for i in ticks]
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.6, 0.45]})
    span = np.flatnonzero(lab)
    for ax in axes[:2]:
        if kind == "spike":
            for s in span:
                ax.axvspan(s - 0.5, s + 0.5, color=t["shade"], zorder=0)
        else:
            ax.axvspan(span[0] - 0.5, span[-1] + 0.5, color=t["shade"], zorder=0)

    ax = axes[0]
    ax.plot(idx, clean[:, 0], color=t["neutral"], linewidth=1.2, label="Real reading")
    ax.plot(idx, raw[:, 0], color=t["series"][0], linewidth=1.6, label="After attack")
    ax.set_ylabel("Active power (kW)")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax.set_title(f"{ATTACK_LABEL[kind]} attack on {c['date']} (shaded = injected minutes)")

    ax = axes[1]
    flag = np.array(c["flag"])
    if kind == "freeze":
        runs = run_lengths(raw[None, :, 0])[0]
        limit = r["thresholds"]["stuck sensor"]["day"]
        ax.plot(idx, runs, color=_color(t, "stuck sensor"), linewidth=1.6)
        ax.axhline(limit, color=t["ink2"], linewidth=1.2, linestyle=(0, (4, 3)))
        ax.annotate(f"longest run in training: {limit:.0f} min", (0, limit), xytext=(2, 4),
                    textcoords="offset points", color=t["ink2"], fontsize=8.5)
        ax.set_ylabel("Identical readings\nin a row")
        hit = runs > limit
        ax.scatter(idx[hit], runs[hit], s=16, color=t["series"][1], zorder=4, label="flagged")
    else:
        s = np.array(c["hmm_minute_score"])
        ax.plot(idx, s, color=_color(t, "HMM"), linewidth=1.4)
        ax.axhline(c["minute_threshold"], color=t["ink2"], linewidth=1.2, linestyle=(0, (4, 3)))
        ax.annotate("minute alarm threshold", (0, c["minute_threshold"]), xytext=(2, 4),
                    textcoords="offset points", color=t["ink2"], fontsize=8.5)
        if flag.any():
            ax.scatter(idx[flag], s[flag], s=18, color=t["series"][1], zorder=4,
                       label="flagged minute")
            ax.legend(loc="upper right", fontsize=8.5)
        ax.set_ylabel("HMM surprise\n−log p(xₜ | past)")
        ax.set_ylim(top=max(s.max(), c["minute_threshold"]) * 1.15)
    if kind == "freeze":
        ax.legend(loc="upper right", fontsize=8.5)

    ax = axes[2]
    order = np.argsort(np.array(r["model"]["means_raw"])[:, 0])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    states = rank[np.array(c["viterbi"])]
    cmap = ListedColormap(t["ordinal"][: len(order)])
    ax.imshow(states[None], aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(order) - 0.5,
              extent=(-0.5, len(lab) - 0.5, 0, 1))
    ax.set_yticks([])
    ax.set_ylabel("State", rotation=0, ha="right", va="center")
    ax.grid(False)
    ax.set_xticks(ticks, tick_labels)
    ax.set_xlabel("Time of day (Viterbi state: lighter = lower consumption)")
    fig.tight_layout(h_pad=0.6)
    return fig


def fig_auc_heatmap(r: dict, t: dict):
    names = DETECTORS + ["HMM + stuck sensor"]
    kinds = list(ATTACK_LABEL)
    m = np.array([[r["headline"][k][d]["auc"]["mean"] for k in kinds] for d in names])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    sns.heatmap(m, annot=True, fmt=".2f", cmap=_seq_cmap(t), vmin=0.5, vmax=1.0, ax=ax,
                linewidths=2, linecolor=t["surface"], cbar_kws={"label": "ROC-AUC", "shrink": 0.8},
                xticklabels=[ATTACK_LABEL[k] for k in kinds], yticklabels=names,
                annot_kws={"fontsize": 10})
    for txt, val in zip(ax.texts, m.ravel(), strict=True):
        txt.set_color("#ffffff" if val > 0.78 else "#191919")
    ax.set_title("Day-level ROC-AUC, mean of 30 trials (3 sd / 30 min)")
    ax.tick_params(length=0)
    ax.grid(False)
    cb = ax.collections[0].colorbar
    cb.outline.set_visible(False)
    cb.ax.yaxis.label.set_color(t["ink2"])
    cb.ax.tick_params(colors=t["ink2"])
    fig.tight_layout()
    return fig


def fig_sweep(trials: pd.DataFrame, t: dict):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True)
    for ax, kind in zip(axes, ATTACK_LABEL, strict=True):
        sub = trials[trials.attack == kind]
        xcol = "magnitude" if kind in ("spike", "level_shift") else "duration"
        for d in DETECTORS:
            g = sub[sub.detector == d].groupby(xcol)["auc"]
            mean, se = g.mean(), g.std() / np.sqrt(g.count())
            ax.fill_between(mean.index, mean - 1.96 * se, mean + 1.96 * se,
                            color=_color(t, d), alpha=0.15, linewidth=0)
            ax.plot(mean.index, mean.values, color=_color(t, d), marker=MARKERS[d],
                    markersize=5.5, markeredgecolor=t["surface"], markeredgewidth=1.2, label=d)
        ax.axhline(0.5, color=t["axis"], linewidth=1)
        ax.set_title(ATTACK_LABEL[kind])
        ax.set_xlabel("size (training sd)" if xcol == "magnitude" else "duration (minutes)")
        ax.set_ylim(0.35, 1.02)
    axes[0].set_ylabel("ROC-AUC (0.5 = chance)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_selection(r: dict, t: dict):
    grid = pd.DataFrame(r["model_selection"]["grid"])
    auc = {int(k): v for k, v in r["model_selection"]["detection_auc"].items()}
    chosen, bic_k = r["model_selection"]["chosen"], r["model_selection"]["bic_choice"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    ax = axes[0]
    ax.plot(grid.n_states, grid.bic / 1000, color=t["series"][0], marker="o", markersize=5)
    b = grid.set_index("n_states").bic[bic_k] / 1000
    ax.annotate(f"lowest BIC: K={bic_k}", (bic_k, b), xytext=(-30, 34),
                textcoords="offset points", color=t["ink"], fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": t["ink2"], "linewidth": 0.8})
    ax.set_title("BIC keeps falling as K grows")
    ax.set_xlabel("Hidden states (K)")
    ax.set_ylabel("BIC (thousands)")
    ax = axes[1]
    ks = sorted(auc)
    ax.plot(ks, [auc[k] for k in ks], color=t["series"][0], marker="o", markersize=5)
    ax.scatter([chosen], [auc[chosen]], s=110, facecolors="none", edgecolors=t["ink"],
               linewidths=1.5, zorder=5)
    ax.annotate(f"chosen: K={chosen}", (chosen, auc[chosen]), xytext=(0, 12),
                textcoords="offset points", ha="center", color=t["ink"], fontsize=8.5)
    lo, hi = min(auc.values()), max(auc.values())
    ax.set_ylim(lo - 0.02, hi + (hi - lo) * 0.25)
    ax.set_title("Validation detection AUC peaks early")
    ax.set_xlabel("Hidden states (K)")
    ax.set_ylabel("Mean ROC-AUC")
    fig.tight_layout()
    return fig


def fig_transitions(r: dict, t: dict):
    mdl = r["model"]
    order = np.argsort(np.array(mdl["means_raw"])[:, 0])
    a = np.array(mdl["transmat"])[np.ix_(order, order)]
    means = np.array(mdl["means_raw"])[order]
    sm3 = mdl["features"].index("Sub_metering_3")
    labels = [f"S{i + 1}\n{m[0]:.2f} kW\n{m[sm3]:.0f} Wh" for i, m in enumerate(means)]
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    sns.heatmap(a, annot=True, fmt=".2f", cmap=_seq_cmap(t), vmin=0, vmax=1, ax=ax, cbar=False,
                linewidths=2, linecolor=t["surface"], xticklabels=labels, yticklabels=labels,
                annot_kws={"fontsize": 9})
    for txt, val in zip(ax.texts, a.ravel(), strict=True):
        txt.set_color("#ffffff" if val > 0.55 else "#191919")
    ax.set_title("Learned transitions (state: power, water heater/AC sub-meter)")
    ax.set_xlabel("to state")
    ax.set_ylabel("from state")
    ax.tick_params(length=0)
    ax.grid(False)
    fig.tight_layout()
    return fig


def fig_benchmark(b: dict, t: dict):
    rows = [("Load data: CSV → Parquet cache", b["load"]["speedup"]),
            ("Daily windows: loop → mask + reshape", b["windowing"]["speedup"]),
            ("HMM scoring: per window → batched", b["forward"]["speedup"])]
    if "training" in b:
        rows.append(("HMM training: depmixS4 → NumPy", b["training"]["speedup_wall"]))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    y = np.arange(len(rows))
    vals = [v for _, v in rows]
    ax.barh(y, vals, height=0.55, color=t["series"][0])
    for yi, v in zip(y, vals, strict=True):
        ax.annotate(f"{v:.1f}×", (v, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", color=t["ink"], fontsize=9, fontweight="bold")
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlabel("Speed-up (same output, best of 3 runs)")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Where vectorization saves time")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- html
def _table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in df.itertuples(index=False)
    )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _picture(name: str, alt: str) -> str:
    return (f'<picture><source srcset="assets/{name}-dark.png" media="(prefers-color-scheme: dark)">'
            f'<img src="assets/{name}-light.png" alt="{html.escape(alt)}" loading="lazy"></picture>')


def _case_caption(r: dict, kind: str) -> str:
    """Describe what the case-study figure actually shows, computed from the same data."""
    c = r["case_study"][kind]
    lab, flag = np.array(c["label"]), np.array(c["flag"])
    if kind == "spike":
        return (f"{int((lab & flag).sum())} of {int(lab.sum())} injected spikes cross the minute "
                f"alarm line, with {int((flag & ~lab).sum())} false minute alarms on the same day.")
    if kind == "freeze":
        limit = r["thresholds"]["stuck sensor"]["day"]
        first = np.flatnonzero(lab & flag)
        when = (f"from minute {first[0] - np.flatnonzero(lab)[0] + 1} of the freeze"
                if first.size else "not at all")
        return (f"Flagged {when}: the longest identical run in the "
                f"{sum(r['data']['windows'][k] for k in ('train', 'val'))} training-period windows "
                f"is {limit:.0f} minutes.")
    order = np.argsort(np.array(r["model"]["means_raw"])[:, 0])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    states = rank[np.array(c["viterbi"])]
    span = np.flatnonzero(lab)
    before = states[max(0, span[0] - 15): span[0]].mean()
    higher = states[span].mean() > before
    if (lab & flag).any():
        return "The shifted minutes cross the alarm line, so the attack is caught as it happens."
    text = "No minute crosses the alarm line on this day."
    if higher:
        text += (" The decoded state (bottom strip) moves to a higher-consumption state for the "
                 "injected half hour: the model explains the attack as the household switching "
                 "something on. That is why a fixed z-score beats the HMM on level shifts.")
    return text


def _fmt(m: dict) -> str:
    return f"{m['mean']:.2f} ± {m['sd']:.2f}"


CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;
--line:rgba(11,11,11,.1);--accent:#257de0}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;
--ink:#efefef;--ink2:#9c9c9c;--line:rgba(255,255,255,.1);--accent:#338ced}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:40px 20px 64px}
h1{font-size:28px;line-height:1.2;margin:0 0 8px}h2{font-size:19px;margin:44px 0 6px}
p{margin:0 0 12px;max-width:78ch}.lede{color:var(--ink2);font-size:16px}
a{color:var(--accent)}.links{display:flex;gap:18px;flex-wrap:wrap;margin:10px 0 0;font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:28px 0 8px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .v{font-size:28px;font-weight:700;line-height:1.15}.tile .l{color:var(--ink2);font-size:13px;margin-top:4px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px;margin:14px 0}
.card img{width:100%;height:auto;display:block}.row{display:grid;grid-template-columns:2.6fr 1fr;gap:14px}
@media (max-width:820px){.row{grid-template-columns:1fr}}
details{margin-top:10px}summary{cursor:pointer;color:var(--ink2);font-size:13.5px}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;font-size:13px;margin-top:8px;width:100%}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
th{color:var(--ink2);font-weight:600}.note{color:var(--ink2);font-size:13.5px}
ul{margin:0 0 12px;padding-left:20px;max-width:80ch}li{margin:4px 0}
footer{margin-top:48px;color:var(--ink2);font-size:13px}
"""


def build_html(r: dict, trials: pd.DataFrame, b: dict, rx: dict | None) -> str:
    h = r["headline"]
    k = r["model_selection"]["chosen"]
    fpr = r["clean_test_fpr"]
    tiles = [
        (f"{h['spike']['HMM']['auc']['mean']:.2f}",
         f"HMM AUC on 3 sd spikes (best baseline {max(h['spike'][d]['auc']['mean'] for d in DETECTORS[1:3]):.2f})"),
        (f"{h['freeze']['HMM + stuck sensor']['recall']['mean']:.0%}",
         "of frozen-meter days caught by HMM + stuck-sensor rule"),
        (f"{fpr['HMM + stuck sensor']:.1%}", "false alarms on clean 2009 test days (target ≤ 5%)"),
    ]
    if rx:
        tiles.append((f"{float(rx['abs_diff']):.0e}",
                      "log-likelihood difference from R's depmixS4, same parameters"))
    if "training" in b:
        tiles.append((f"{b['training']['speedup_wall']:.1f}×", "faster HMM training than depmixS4"))
    tile_html = "".join(f'<div class="tile"><div class="v">{v}</div><div class="l">{html.escape(label)}</div></div>'
                        for v, label in tiles)

    names = DETECTORS + ["HMM + stuck sensor"]
    head_rows = []
    for kind in ATTACK_LABEL:
        for d in names:
            m = h[kind][d]
            head_rows.append([ATTACK_LABEL[kind], d, _fmt(m["auc"]), _fmt(m["ap"]),
                              f"{m['precision']['mean']:.2f}", f"{m['recall']['mean']:.2f}",
                              f"{m['f1']['mean']:.2f}", f"{m['fpr']['mean']:.3f}",
                              f"{m['event_recall']['mean']:.2f}"])
    head_tbl = _table(pd.DataFrame(head_rows, columns=[
        "Attack", "Detector", "ROC-AUC", "Avg precision", "Precision", "Recall", "F1",
        "False-positive rate", "Attacks localized (minute level)"]))

    sweep_tbl = (trials.groupby(["attack", "magnitude", "duration", "detector"])["auc"].mean()
                 .round(3).reset_index())
    sweep_tbl["setting"] = np.where(sweep_tbl.attack.isin(["spike", "level_shift"]),
                                    sweep_tbl.magnitude.astype(str) + " sd",
                                    sweep_tbl.duration.astype(str) + " min")
    sweep_tbl = sweep_tbl.pivot_table(index=["attack", "setting"], columns="detector",
                                      values="auc").reset_index()[["attack", "setting"] + DETECTORS]

    grid = pd.DataFrame(r["model_selection"]["grid"])
    auc = r["model_selection"]["detection_auc"]
    sel_tbl = pd.DataFrame({
        "K": grid.n_states, "Parameters": grid.n_params,
        "Train log-lik / reading": grid.train_loglik_per_obs.round(3),
        "Validation log-lik / reading": grid.val_loglik_per_obs.round(3),
        "BIC": grid.bic.round(0).astype(int),
        "Validation detection AUC": [round(auc[str(x)], 3) for x in grid.n_states],
        "Fit seconds (5 restarts)": grid.fit_seconds.round(1),
    })

    rep = r["reproduce_2024"]
    rep_tbl = pd.DataFrame([[key, f"{v['loglik_per_reading']:.3f}", f"{v['days_flagged']:.0%}"]
                            for key, v in rep.items()],
                           columns=["2024 injection (share of points × U(2,5))",
                                    "Log-likelihood per reading", "Test days flagged"])

    bench_rows = [["Load data", f"{b['load']['csv_seconds']:.2f} s (CSV)",
                   f"{b['load']['parquet_seconds'] * 1000:.0f} ms (Parquet)",
                   f"{b['load']['speedup']:.0f}×"],
                  ["Build 154 daily windows", f"{b['windowing']['loop_seconds'] * 1000:.0f} ms",
                   f"{b['windowing']['vectorized_seconds'] * 1000:.0f} ms",
                   f"{b['windowing']['speedup']:.1f}×"],
                  ["Score 154 windows (forward pass)",
                   f"{b['forward']['per_window_seconds'] * 1000:.0f} ms",
                   f"{b['forward']['batched_seconds'] * 1000:.0f} ms",
                   f"{b['forward']['speedup']:.0f}×"]]
    if "training" in b:
        tr = b["training"]
        bench_rows.append([f"Fit a {tr['n_states']}-state HMM (90 windows)",
                           f"{tr['depmixS4_seconds']:.2f} s (depmixS4, {tr['depmixS4_iterations']} it.)",
                           f"{tr['python_seconds']:.2f} s (NumPy, {tr['python_iterations']} it.)",
                           f"{tr['speedup_wall']:.1f}× ({tr['speedup_per_iteration']:.1f}× per it.)"])
    bench_tbl = _table(pd.DataFrame(bench_rows, columns=["Step", "Before", "After", "Speed-up"]))

    tl = r["timeline"]
    tl_tbl = _table(pd.DataFrame({
        "Date": tl["dates"], "Attack injected": [a or "none" for a in tl["attack"]],
        "Day score": np.round(tl["score"], 3), "Flagged": ["yes" if f else "no" for f in tl["flagged"]],
    }))

    d = r["data"]
    w = d["windows"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Electricity grid anomaly detection with HMMs: results dashboard</title><style>{CSS}</style></head>
<body><main>
<h1>Electricity grid anomaly detection with hidden Markov models</h1>
<p class="lede">An HMM learns how a household normally uses power on Friday mornings (06:00–09:00),
then flags readings it finds surprising. It is trained on {w['train']} windows from Dec 2006 to
Jan 2009 and tested on {w['test']} unseen Fridays in 2009, against four kinds of injected
false-data attack and three baselines.</p>
<div class="links"><a href="https://github.com/DaiwikMarrott/Analyzing-Electricity-Grids-using-Markov-Models">Code on GitHub</a>
<a href="CMPT318_Report.html">Original 2024 course report</a>
<a href="https://github.com/DaiwikMarrott/Analyzing-Electricity-Grids-using-Markov-Models/blob/main/results/metrics.json">Raw results (metrics.json)</a></div>

<div class="tiles">{tile_html}</div>

<h2>Injected attacks vs. detector alarms</h2>
<p>One trial over the whole test period. Half the Fridays get a random attack (3 sd or 30 minutes);
the detector (HMM + stuck-sensor rule, {k} hidden states) raises an alarm when the day score crosses
the threshold. The threshold was set on clean training-period days only.</p>
<div class="row"><div class="card">{_picture("timeline", "Scatter of day anomaly scores for each 2009 test Friday, attacked days marked by attack type, with the alarm threshold")}</div>
<div class="card">{_picture("confusion", "Confusion matrix of attacked and clean days against flagged and not flagged")}</div></div>
<details><summary>Table view: every test day</summary>{tl_tbl}</details>

<h2>Inside one attacked day</h2>
<p>The HMM scores every minute by how surprising it is given everything earlier that morning,
−log p(xₜ | x₁…xₜ₋₁), so it can point at <em>when</em> an attack happens, not only which day.</p>
<div class="card">{_picture("case-spike", "Spike attack: active power with five injected spikes shaded, the HMM surprise per minute with flagged minutes, and the decoded hidden state")}</div>
<p class="note">{_case_caption(r, "spike")}</p>
<div class="card">{_picture("case-level_shift", "Level-shift attack: active power with the injected 30 minutes shaded, the HMM surprise per minute, and the decoded hidden state")}</div>
<p class="note">{_case_caption(r, "level_shift")}</p>
<p>A frozen meter repeats its last reading. Every frozen value looks normal on its own, so no
likelihood model can flag it, but active power is recorded to the watt and almost never repeats.</p>
<div class="card">{_picture("case-freeze", "Freeze attack: active power held constant for 30 minutes, and the run of identical readings crossing the training maximum")}</div>
<p class="note">{_case_caption(r, "freeze")}</p>

<h2>Which detector catches which attack</h2>
<div class="card">{_picture("auc", "Heatmap of ROC-AUC by detector and attack")}</div>
<details><summary>Table view: all metrics at the headline setting (mean ± sd over 30 trials)</summary>{head_tbl}</details>
<div class="card">{_picture("sweep", "ROC-AUC against attack size or duration for each detector, four panels")}</div>
<details><summary>Table view: AUC for every setting</summary>{_table(sweep_tbl.round(3))}</details>
<ul>
<li><b>Spikes:</b> the HMM is the best single detector, because it judges each reading against the
household's current state rather than against the whole day.</li>
<li><b>Level shifts:</b> a plain z-score does slightly better. A sustained jump looks to the HMM
like the household switching on an appliance (moving to a high-consumption state), so it is less
surprised than a fixed threshold is.</li>
<li><b>Freeze:</b> only the stuck-sensor rule catches it, with no false alarms on clean days.</li>
<li><b>Replay:</b> no detector beats chance. Looped data is genuine data, so catching it needs
something other than the readings themselves (signed timestamps, a second meter, network logs).</li>
</ul>

<h2>Choosing the number of hidden states</h2>
<div class="row"><div class="card">{_picture("selection", "BIC and validation detection AUC against the number of hidden states")}</div>
<div class="card">{_picture("transitions", "Heatmap of the learned transition matrix")}</div></div>
<p>27.5% of reactive-power readings are exactly 0, and the sub-meter piles up at 0, 1 and 18 Wh.
Extra states lock onto those point masses, so BIC rewards every state added. K was therefore chosen
by detection AUC on held-out validation days, and the test days were never used for any choice.</p>
<details><summary>Table view: every K</summary>{_table(sel_tbl)}</details>

<h2>Re-running the 2024 experiment</h2>
<p>The course project multiplied 1–3% of all test readings by 2–5× and made one yes/no decision for the
whole test set. Run through the calibrated detector, the same injection is flagged on this share of days:</p>
{_table(rep_tbl)}

<h2>Speed</h2>
<div class="card">{_picture("benchmark", "Bar chart of speed-ups from vectorization")}</div>
{bench_tbl}
<p class="note">{html.escape(b['machine'])}. Each comparison checks that both versions produce the same output.</p>

<h2>Method</h2>
<ul>
<li>Data: {d['rows']:,} one-minute readings ({d['first'][:10]} to {d['last'][:10]}), linear interpolation of gaps,
standardized with statistics from training rows only.</li>
<li>Model: diagonal Gaussian HMM written in NumPy (log-space forward-backward, Baum-Welch, Viterbi),
with a variance floor so no state can collapse onto a repeated value. Same parameters give the same
log-likelihood as R's depmixS4.</li>
<li>Evaluation: 30 random trials per setting; thresholds from 5-fold out-of-fold scores on all
{w['train'] + w['val']} training-period windows at a 5% false-alarm target.</li>
</ul>
<footer>Generated {date.today().isoformat()} by <code>python -m gridhmm dashboard</code> from
<code>results/metrics.json</code>. Built on the CMPT 318 (Fall 2024) group project by Sanchit Jain,
Priyansh Sarvaiya, Daiwik Marrott and Luvveer Singh Lamba.</footer>
</main></body></html>
"""


def render(results_dir: Path = Path("results"), out_dir: Path = Path("docs")) -> Path:
    r = json.loads((results_dir / "metrics.json").read_text())
    trials = pd.read_csv(results_dir / "trials.csv")
    bench_path = results_dir / "benchmark.json"
    if not bench_path.exists():
        raise SystemExit("results/benchmark.json missing: run scripts/benchmark.py first")
    b = json.loads(bench_path.read_text())
    rx_path = results_dir / "r_crosscheck" / "summary.csv"
    rx = (pd.read_csv(rx_path).set_index("metric")["value"].to_dict()
          if rx_path.exists() else None)
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    figures = {
        "timeline": lambda t: fig_timeline(r, t),
        "confusion": lambda t: fig_confusion(r, t),
        "case-spike": lambda t: fig_case(r, t, "spike"),
        "case-level_shift": lambda t: fig_case(r, t, "level_shift"),
        "case-freeze": lambda t: fig_case(r, t, "freeze"),
        "auc": lambda t: fig_auc_heatmap(r, t),
        "sweep": lambda t: fig_sweep(trials, t),
        "selection": lambda t: fig_selection(r, t),
        "transitions": lambda t: fig_transitions(r, t),
    }
    figures["benchmark"] = lambda t: fig_benchmark(b, t)
    for mode, theme in THEMES.items():
        _style(theme)
        for name, make in figures.items():
            fig = make(theme)
            fig.savefig(assets / f"{name}-{mode}.png", dpi=160)
            plt.close(fig)
    out = out_dir / "index.html"
    out.write_text(build_html(r, trials, b, rx))
    return out
