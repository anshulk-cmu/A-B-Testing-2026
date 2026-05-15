"""Generate publication-quality figures for the AI Disclosure A/B test.

Produces 12 PNGs in <project_root>/figures/, one per analytic question:
  01 sample overview          02 composite means + 95% CI
  03 synth distributions      04 human distributions
  05 manip/attn pass rates    06 Cohen's d forest
  07 Cronbach alpha           08 synth vs human validation scatter
  09 item x condition heatmap 10 item correlation matrix
  11 OLS treatment betas      12 demographic mix
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

HUMAN_CSV = ROOT / "results" / "human_clean.csv"
SYNTH_CSV = ROOT / "code" / "synthetic_gen" / "outputs" / "synthetic_v2.csv"
COMBINED_CSV = ROOT / "results" / "combined.csv"
CONFIG_JSON = ROOT / "code" / "synthetic_gen" / "synthetic_v2_config.json"

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
CONDITIONS = ["Control", "TreatmentA", "TreatmentB"]
COND_LABELS = {
    "Control": "Control",
    "TreatmentA": "Treatment A\n(AI-generated)",
    "TreatmentB": "Treatment B\n(AI + human-reviewed)",
}
COND_SHORT = {"Control": "Control", "TreatmentA": "T-A", "TreatmentB": "T-B"}

DVS = ["Behavioral_Intentions", "Trust", "Perceived_Fairness", "Perceived_Care"]
DV_LABELS = {
    "Behavioral_Intentions": "Behavioral Intentions",
    "Trust": "Trust",
    "Perceived_Fairness": "Perceived Fairness",
    "Perceived_Care": "Perceived Care",
}

ITEMS_BY_DV = {
    "Behavioral_Intentions": ["Reapply", "Recommend"],
    "Trust": ["Trust_Fair", "Trust_Intentions", "Trust_Integrity"],
    "Perceived_Fairness": ["Fair_Communication", "Fair_Respectful", "Fair_Consideration"],
    "Perceived_Care": ["Care_Effort", "Care_Values"],
}
ALL_ITEMS = [it for items in ITEMS_BY_DV.values() for it in items]

SOURCES = ["Human", "Synthetic", "Combined"]
SOURCE_COLORS = {"Human": "#B07B53", "Synthetic": "#4C72B0", "Combined": "#8172B3"}
COND_COLORS = {"Control": "#4C72B0", "TreatmentA": "#DD8452", "TreatmentB": "#55A868"}

# ------------------------------------------------------------------
# Style
# ------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.family": "DejaVu Sans",
})

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def load_data():
    human = pd.read_csv(HUMAN_CSV)
    synth = pd.read_csv(SYNTH_CSV).rename(columns={"group": "Condition"})
    synth["Source"] = "synth"
    combined = pd.read_csv(COMBINED_CSV)
    if "group" in combined.columns and "Condition" not in combined.columns:
        combined = combined.rename(columns={"group": "Condition"})
    config = json.load(open(CONFIG_JSON))
    return human, synth, combined, config


def mean_ci(values, conf=0.95):
    n = len(values)
    if n < 2:
        return values.mean(), 0.0
    se = stats.sem(values)
    h = se * stats.t.ppf((1 + conf) / 2.0, n - 1)
    return values.mean(), h


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return (x.mean() - y.mean()) / sp if sp > 0 else np.nan


def cronbach_alpha(items_df):
    X = items_df.dropna().astype(float)
    k = X.shape[1]
    if k < 2:
        return np.nan
    iv = X.var(axis=0, ddof=1).sum()
    tv = X.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv > 0 else np.nan


def get_df_by_source(human, synth, combined, src):
    return {"Human": human, "Synthetic": synth, "Combined": combined}[src]


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.name}")


# ------------------------------------------------------------------
# 01 — Sample overview: counts per condition x source
# ------------------------------------------------------------------
def fig_01_sample_overview(human, synth):
    fig, ax = plt.subplots(figsize=(9, 5))
    rows = []
    for src, df in [("Human (n=68)", human), ("Synthetic (n=1200)", synth)]:
        for c in CONDITIONS:
            rows.append({"Source": src, "Condition": c, "n": (df["Condition"] == c).sum()})
    plot_df = pd.DataFrame(rows)
    sns.barplot(
        data=plot_df, x="Source", y="n", hue="Condition",
        palette=[COND_COLORS[c] for c in CONDITIONS], ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2, fontsize=9)
    ax.set_title("Sample composition by condition", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Number of respondents")
    ax.legend(title="Condition", loc="upper left", framealpha=0.95)
    save(fig, "01_sample_overview.png")


# ------------------------------------------------------------------
# 02 — Composite means with 95% CI, 3 source panels x 4 DVs
# ------------------------------------------------------------------
def fig_02_means_by_condition(human, synth, combined):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    for ax, (label, df) in zip(axes, [("Human (n=68)", human),
                                       ("Synthetic (n=1200)", synth),
                                       ("Combined (n=1268)", combined)]):
        rows = []
        for dv in DVS:
            for c in CONDITIONS:
                vals = df.loc[df["Condition"] == c, dv].dropna()
                m, ci = mean_ci(vals)
                rows.append({"DV": DV_LABELS[dv], "Condition": c, "mean": m, "ci": ci})
        plot_df = pd.DataFrame(rows)
        sns.barplot(
            data=plot_df, x="DV", y="mean", hue="Condition",
            palette=[COND_COLORS[c] for c in CONDITIONS], ax=ax,
            errorbar=None,
        )
        # add error bars manually
        for i, dv in enumerate(DVS):
            for j, c in enumerate(CONDITIONS):
                row = plot_df[(plot_df["DV"] == DV_LABELS[dv]) & (plot_df["Condition"] == c)].iloc[0]
                x = i - 0.27 + j * 0.27
                ax.errorbar(x, row["mean"], yerr=row["ci"], fmt="none",
                            ecolor="#222", elinewidth=1.1, capsize=3.5)
        ax.set_title(label, pad=10)
        ax.set_xlabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=18, ha="right")
        ax.set_ylim(2.5, 5.2)
        ax.axhline(4, ls=":", lw=0.8, color="#888", zorder=0)
        if ax is axes[0]:
            ax.set_ylabel("Composite mean (1–7 Likert)")
        else:
            ax.set_ylabel("")
        ax.legend_.remove()
    handles = [plt.Rectangle((0, 0), 1, 1, color=COND_COLORS[c]) for c in CONDITIONS]
    fig.legend(handles, [COND_LABELS[c].replace("\n", " ") for c in CONDITIONS],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Composite means by condition (95% CI)", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "02_means_by_condition.png")


# ------------------------------------------------------------------
# 03 — Synthetic distributions (violins) per DV
# ------------------------------------------------------------------
def fig_03_distributions_synth(synth):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, dv in zip(axes.flat, DVS):
        sns.violinplot(
            data=synth, x="Condition", y=dv, order=CONDITIONS,
            palette=[COND_COLORS[c] for c in CONDITIONS],
            inner="quartile", cut=0, linewidth=1.1, ax=ax,
        )
        # overlay means as white dots
        for j, c in enumerate(CONDITIONS):
            m = synth.loc[synth["Condition"] == c, dv].mean()
            ax.scatter([j], [m], color="white", edgecolor="black", s=40, zorder=5)
        ax.set_title(DV_LABELS[dv], pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Composite score")
        ax.set_xticklabels([COND_SHORT[c] for c in CONDITIONS])
        ax.set_ylim(0.7, 7.3)
    fig.suptitle("Synthetic composite distributions by condition (n=1,200)",
                 y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "03_distributions_synth.png")


# ------------------------------------------------------------------
# 04 — Human distributions (box + strip)
# ------------------------------------------------------------------
def fig_04_distributions_human(human):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, dv in zip(axes.flat, DVS):
        sns.boxplot(
            data=human, x="Condition", y=dv, order=CONDITIONS,
            palette=[COND_COLORS[c] for c in CONDITIONS],
            width=0.55, fliersize=0, ax=ax, linewidth=1.1,
        )
        sns.stripplot(
            data=human, x="Condition", y=dv, order=CONDITIONS,
            color="black", size=3.2, alpha=0.55, jitter=0.18, ax=ax,
        )
        ax.set_title(DV_LABELS[dv], pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Composite score")
        ax.set_xticklabels([COND_SHORT[c] for c in CONDITIONS])
        ax.set_ylim(0.7, 7.3)
    fig.suptitle("Human composite distributions by condition (n=68)",
                 y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "04_distributions_human.png")


# ------------------------------------------------------------------
# 05 — Manipulation + attention pass rates
# ------------------------------------------------------------------
def fig_05_pass_rates(human, synth, config):
    # human_clean.csv has BOTH snake_case (manip_pass, attn_pass) and a PascalCase
    # 'Manip_Pass' (set by analysis_three_way.py). Drop the duplicate before
    # renaming so we don't end up with two columns of the same name.
    h = human.drop(columns=["Manip_Pass"], errors="ignore").rename(
        columns={"manip_pass": "Manip_Pass", "attn_pass": "Attn_Pass"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, check, col in zip(axes, ["Manipulation pass", "Attention pass"],
                              ["Manip_Pass", "Attn_Pass"]):
        rows = []
        for c in CONDITIONS:
            rows.append({"Condition": c, "Source": "Human (n=68)",
                         "rate": float(h.loc[h["Condition"] == c, col].mean())})
            rows.append({"Condition": c, "Source": "Synthetic (n=1,200)",
                         "rate": float(synth.loc[synth["Condition"] == c, col].mean())})
        target_key = "manip_pass" if check == "Manipulation pass" else "attn_pass"
        for c in CONDITIONS:
            rows.append({"Condition": c, "Source": "Target (config)",
                         "rate": float(config["pass_rates"][target_key][c])})
        plot_df = pd.DataFrame(rows)
        plot_df["rate"] = plot_df["rate"].astype(float)
        palette = ["#B07B53", "#4C72B0", "#999999"]
        sns.barplot(data=plot_df, x="Condition", y="rate", hue="Source",
                    palette=palette, ax=ax,
                    order=CONDITIONS,
                    hue_order=["Human (n=68)", "Synthetic (n=1,200)", "Target (config)"])
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
        ax.set_title(check, pad=10)
        ax.set_xticklabels([COND_LABELS[c] for c in CONDITIONS], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Pass rate")
        ax.set_ylim(0, 1.15)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.suptitle("Manipulation and attention check pass rates",
                 y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "05_pass_rates.png")


# ------------------------------------------------------------------
# 06 — Cohen's d forest plot (3 contrasts per DV; human/synth/combined)
# ------------------------------------------------------------------
def fig_06_effect_sizes(human, synth, combined):
    contrasts = [("Control", "TreatmentA", "C – A"),
                 ("TreatmentB", "TreatmentA", "B – A"),
                 ("Control", "TreatmentB", "C – B")]
    sources = [("Human", human), ("Synthetic", synth), ("Combined", combined)]

    fig, axes = plt.subplots(1, 4, figsize=(15, 5.5), sharex=True)
    for ax, dv in zip(axes, DVS):
        ys = []
        labels = []
        ds = []
        colors = []
        i = 0
        for ca, cb, clab in contrasts:
            for src_name, src_df in sources:
                x = src_df.loc[src_df["Condition"] == ca, dv].dropna()
                y = src_df.loc[src_df["Condition"] == cb, dv].dropna()
                d = cohens_d(x, y)
                ys.append(i)
                labels.append(f"{clab}  {src_name}")
                ds.append(d)
                colors.append(SOURCE_COLORS[src_name])
                i += 1
            i += 1  # spacing between contrasts
        ax.axvline(0, color="#444", lw=0.9, zorder=0)
        for thr, ls in [(0.2, ":"), (0.5, "--")]:
            ax.axvline(thr, color="#bbb", lw=0.7, ls=ls, zorder=0)
            ax.axvline(-thr, color="#bbb", lw=0.7, ls=ls, zorder=0)
        ax.scatter(ds, ys, c=colors, s=60, zorder=3, edgecolor="black", linewidth=0.4)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(DV_LABELS[dv], pad=8)
        ax.set_xlim(-0.7, 0.7)
        if ax is axes[0]:
            ax.set_xlabel("Cohen's d")
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=SOURCE_COLORS[s], markeredgecolor="black",
                          markersize=9, label=s) for s in SOURCES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Cohen's d for between-condition contrasts",
                 y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "06_effect_sizes.png")


# ------------------------------------------------------------------
# 07 — Cronbach alpha per DV per source
# ------------------------------------------------------------------
def fig_07_reliability(human, synth, combined):
    rows = []
    for src_name, df in [("Human", human), ("Synthetic", synth), ("Combined", combined)]:
        for dv, items in ITEMS_BY_DV.items():
            a = cronbach_alpha(df[items])
            rows.append({"Source": src_name, "DV": DV_LABELS[dv], "alpha": a})
    plot_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=plot_df, x="DV", y="alpha", hue="Source",
        palette=[SOURCE_COLORS[s] for s in SOURCES], ax=ax,
        hue_order=SOURCES,
    )
    ax.axhline(0.78, color="red", ls="--", lw=1.1, label="Acceptable threshold (0.78)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
    ax.set_title("Internal consistency by scale (Cronbach's α)", pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("Cronbach's α")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    save(fig, "07_reliability.png")


# ------------------------------------------------------------------
# 08 — Synthetic vs human validation scatter: 12 condition x DV means
# ------------------------------------------------------------------
def fig_08_validation_scatter(human, synth):
    rows = []
    for dv in DVS:
        for c in CONDITIONS:
            h = human.loc[human["Condition"] == c, dv].mean()
            s = synth.loc[synth["Condition"] == c, dv].mean()
            rows.append({"DV": dv, "Condition": c, "human": h, "synth": s})
    plot_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.plot([2, 5.5], [2, 5.5], color="#888", ls="--", lw=1, label="y = x (perfect match)")
    for dv in DVS:
        sub = plot_df[plot_df["DV"] == dv]
        ax.scatter(sub["human"], sub["synth"], s=85,
                   label=DV_LABELS[dv], edgecolor="black", linewidth=0.6)
        for _, r in sub.iterrows():
            ax.annotate(COND_SHORT[r["Condition"]],
                        (r["human"], r["synth"]), xytext=(5, 4),
                        textcoords="offset points", fontsize=8, color="#444")
    ax.set_xlabel("Human mean (n=68)")
    ax.set_ylabel("Synthetic mean (n=1,200)")
    ax.set_title("Synthetic vs. human condition × DV means", pad=10)
    ax.set_xlim(2.8, 5.2)
    ax.set_ylim(2.8, 5.2)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    save(fig, "08_synth_vs_human_scatter.png")


# ------------------------------------------------------------------
# 09 — Item x condition mean heatmap (synthetic)
# ------------------------------------------------------------------
def fig_09_item_heatmap(synth):
    mat = pd.DataFrame(index=ALL_ITEMS, columns=CONDITIONS, dtype=float)
    for item in ALL_ITEMS:
        for c in CONDITIONS:
            mat.loc[item, c] = synth.loc[synth["Condition"] == c, item].mean()
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdYlBu_r",
                vmin=2.5, vmax=5.5, cbar_kws={"label": "Mean (1–7)"},
                linewidths=0.4, linecolor="white", ax=ax,
                annot_kws={"fontsize": 9, "fontweight": "bold"})
    # add construct separators
    boundaries = [2, 5, 8]  # after BI(2), Trust(3), Fairness(3)
    for b in boundaries:
        ax.axhline(b, color="black", lw=1.5)
    ax.set_title("Item means by condition (synthetic, n=1,200)", pad=12)
    ax.set_xlabel("Condition")
    ax.set_ylabel("")
    ax.set_xticklabels([COND_LABELS[c] for c in CONDITIONS], rotation=0, fontsize=9)
    fig.tight_layout()
    save(fig, "09_item_means_heatmap.png")


# ------------------------------------------------------------------
# 10 — Item correlation matrix (synthetic)
# ------------------------------------------------------------------
def fig_10_correlation_matrix(synth):
    corr = synth[ALL_ITEMS].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    mask = np.zeros_like(corr, dtype=bool)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-0.2, vmax=1, center=0.4,
                square=True, linewidths=0.4, linecolor="white",
                cbar_kws={"label": "Pearson r", "shrink": 0.7},
                annot_kws={"fontsize": 7.5}, ax=ax)
    boundaries = [2, 5, 8]
    for b in boundaries:
        ax.axhline(b, color="black", lw=1.5)
        ax.axvline(b, color="black", lw=1.5)
    ax.set_title("Item correlation matrix — synthetic (n=1,200)\nBlocks = constructs",
                 pad=12)
    fig.tight_layout()
    save(fig, "10_correlation_matrix.png")


# ------------------------------------------------------------------
# 11 — OLS treatment betas per DV per source, with 95% CIs
# ------------------------------------------------------------------
def fig_11_ols_coefficients(human, synth, combined):
    rows = []
    for src_name, df in [("Human", human), ("Synthetic", synth), ("Combined", combined)]:
        d = df.copy()
        d["treatA"] = (d["Condition"] == "TreatmentA").astype(int)
        d["treatB"] = (d["Condition"] == "TreatmentB").astype(int)
        for dv in DVS:
            m = smf.ols(f"{dv} ~ treatA + treatB", data=d).fit()
            for term, lab in [("treatA", "β: Treatment A vs Control"),
                              ("treatB", "β: Treatment B vs Control")]:
                ci_lo, ci_hi = m.conf_int().loc[term]
                rows.append({
                    "Source": src_name, "DV": DV_LABELS[dv], "Coef": lab,
                    "beta": m.params[term],
                    "ci_lo": ci_lo, "ci_hi": ci_hi,
                    "p": m.pvalues[term],
                })
    plot_df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, coef_label in zip(axes, plot_df["Coef"].unique()):
        sub = plot_df[plot_df["Coef"] == coef_label].copy()
        # y positions
        sub = sub.reset_index(drop=True)
        y_positions = {}
        i = 0
        for dv in DVS:
            for src in SOURCES:
                row = sub[(sub["DV"] == DV_LABELS[dv]) & (sub["Source"] == src)]
                if len(row):
                    y_positions[(dv, src)] = i
                    i += 1
            i += 1  # gap between DVs
        for dv in DVS:
            for src in SOURCES:
                row = sub[(sub["DV"] == DV_LABELS[dv]) & (sub["Source"] == src)].iloc[0]
                y = y_positions[(dv, src)]
                ax.errorbar(row["beta"], y,
                            xerr=[[row["beta"] - row["ci_lo"]], [row["ci_hi"] - row["beta"]]],
                            fmt="o", color=SOURCE_COLORS[src],
                            markeredgecolor="black", markeredgewidth=0.4,
                            markersize=7, elinewidth=1.4, capsize=3)
                if row["p"] < 0.05:
                    ax.text(row["ci_hi"] + 0.02, y, "*", color="red",
                            fontsize=11, va="center", fontweight="bold")
        ax.axvline(0, color="#444", lw=0.9)
        ytick_pos = [y_positions[(dv, "Synthetic")] for dv in DVS]
        ax.set_yticks(ytick_pos)
        ax.set_yticklabels([DV_LABELS[dv] for dv in DVS], fontsize=10)
        ax.invert_yaxis()
        ax.set_title(coef_label, pad=10)
        ax.set_xlabel("OLS coefficient (units: Likert points)")
        ax.set_xlim(-1.1, 0.8)
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=SOURCE_COLORS[s], markeredgecolor="black",
                          markersize=9, label=s) for s in SOURCES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Treatment effects on each composite (OLS, Control = reference)\n"
                 "* = p < 0.05",
                 y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "11_ols_coefficients.png")


# ------------------------------------------------------------------
# 12 — Demographics
# ------------------------------------------------------------------
def fig_12_demographics(human, synth):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cols_and_titles = [
        ("Gender", "Gender", axes[0, 0]),
        ("Field_of_Study", "Field of study", axes[0, 1]),
        ("Job_Search_Status", "Job search status", axes[1, 0]),
        ("AI_Usage_Freq", "AI usage frequency (1–5)", axes[1, 1]),
    ]
    for col, title, ax in cols_and_titles:
        rows = []
        for src_name, df in [("Human", human), ("Synthetic", synth)]:
            vc = df[col].value_counts(normalize=True).sort_index()
            for k, v in vc.items():
                rows.append({"Category": str(k), "Source": src_name, "share": v})
        plot_df = pd.DataFrame(rows)
        # sort categories by human share desc
        order = (plot_df[plot_df["Source"] == "Human"]
                 .sort_values("share", ascending=False)["Category"].tolist())
        for k in plot_df["Category"].unique():
            if k not in order:
                order.append(k)
        sns.barplot(data=plot_df, x="Category", y="share", hue="Source",
                    palette=[SOURCE_COLORS["Human"], SOURCE_COLORS["Synthetic"]],
                    order=order, ax=ax)
        ax.set_title(title, pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Share of sample")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
        ax.legend(loc="upper right", fontsize=8)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=1, fontsize=7)
    fig.suptitle("Demographic composition: human vs synthetic",
                 y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "12_demographics.png")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    print(f"Loading data from {ROOT} ...")
    human, synth, combined, config = load_data()
    print(f"  Human n={len(human)}   Synthetic n={len(synth)}   Combined n={len(combined)}")
    print(f"Writing figures to {FIG_DIR}/")
    fig_01_sample_overview(human, synth)
    fig_02_means_by_condition(human, synth, combined)
    fig_03_distributions_synth(synth)
    fig_04_distributions_human(human)
    fig_05_pass_rates(human, synth, config)
    fig_06_effect_sizes(human, synth, combined)
    fig_07_reliability(human, synth, combined)
    fig_08_validation_scatter(human, synth)
    fig_09_item_heatmap(synth)
    fig_10_correlation_matrix(synth)
    fig_11_ols_coefficients(human, synth, combined)
    fig_12_demographics(human, synth)
    print("Done.")


if __name__ == "__main__":
    main()
