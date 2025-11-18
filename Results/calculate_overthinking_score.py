"""
How to run:
  python calculate_overthinking_score.py --input "AutoMetrics_combined_long.xlsx" --outdir results

Required libraries to install:
  pip install pandas numpy openpyxl matplotlib seaborn scipy
"""

import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({"figure.dpi": 160})

EXPECTED_COLS = {
    "X1": "X1\u200b: Self-reflection",
    "X2": "X2\u200b: Hesitation words",
    "X3": "X3\u200b: Logical progression",
    "X4": "X4\u200b: Unique Answers",
    "X5": "X5\u200b: Number of Loops (A-B-A)",
    "X6": "X6\u200b: Contradict w/o revising",
    "X7": "X7\u200b: Revise w/o contradicting",
}

def find_col(df, name):
    """Match column even if zero-width space differs."""
    if name in df.columns:
        return name
    target = name.replace("\u200b","")
    for c in df.columns:
        if str(c).replace("\u200b","") == target:
            return c
    return None

def count_words(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    # simple word split on whitespace
    return len(re.findall(r"\S+", text))

def count_sentences(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    # split on ., !, ? (conservative)
    parts = re.split(r"[.!?]+", text)
    # count non-empty fragments
    return sum(1 for p in parts if p.strip())

# --------- Penalty functions ---------
def f_x1_self_reflection(x):
    # x = proportion of sentences with reflection
    return x**2

def f_x2_hesitation_rate_per_word(x):
    # normal (no penalty) if 0.02 ≤ x ≤ 0.04, else quadratic
    if 0.02 <= x <= 0.04:
        return 0.0
    return ((x - 0.02)/0.02)**2

def f_x3_logical_prog_rate_per_word(x):
    # normal (no penalty) if 0.013 ≤ x ≤ 0.026, else quadratic (centered at 0.02)
    if 0.013 <= x <= 0.026:
        return 0.0
    return ((x - 0.02)/0.02)**2

def f_x4_unique_conclusions_ratio(x):
    return (1 - x)**2

def f_x5_loops_ratio(x):
    return x**2

def f_x6_contradict_ratio(x):
    return np.sqrt(x)

def f_x7_revise_ratio(x):
    return x

# --------- Main pipeline ---------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to AutoMetrics_combined_long.xlsx (or .csv)")
    ap.add_argument("--outdir", default="results", help="Output directory")
    ap.add_argument("--response_col", default="Response", help="Column name that holds the model response text")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    figdir = outdir / "figures"; figdir.mkdir(exist_ok=True)

    # Load
    in_path = Path(args.input)
    if in_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(in_path)
    else:
        df = pd.read_csv(in_path)

    # Columns mapping
    colmap = {}
    for k, v in EXPECTED_COLS.items():
        col = find_col(df, v)
        if col is None:
            raise SystemExit(f"Missing column: {v}\nAvailable: {list(df.columns)}")
        colmap[k] = col

    resp_col = args.response_col
    if resp_col not in df.columns:
        # try to find a response column
        candidates = [c for c in df.columns if "response" in c.lower()]
        if not candidates:
            raise SystemExit(f"Could not find Response column ('{resp_col}').")
        resp_col = candidates[0]

    # Word / sentence counts
    df["WordCount"] = df[resp_col].apply(count_words)
    df["SentenceCount"] = df[resp_col].apply(count_sentences)

    # ---- Convert counts to rates ----
    # X1: Self-reflection -> proportion of sentences with reflection
    x1_count = pd.to_numeric(df[colmap["X1"]], errors="coerce").fillna(0)
    x1_rate = x1_count / df["SentenceCount"].replace(0, np.nan)
    x1_rate = x1_rate.fillna(0.0).clip(0, 1)  # safe bounds

    # X2: Hesitation words -> per-word rate
    x2_count = pd.to_numeric(df[colmap["X2"]], errors="coerce").fillna(0)
    x2_rate = x2_count / df["WordCount"].replace(0, np.nan)
    x2_rate = x2_rate.fillna(0.0)

    # X3: Logical progression -> per-word rate
    x3_count = pd.to_numeric(df[colmap["X3"]], errors="coerce").fillna(0)
    x3_rate = x3_count / df["WordCount"].replace(0, np.nan)
    x3_rate = x3_rate.fillna(0.0)

    # For X4..X7 we need ratios over "total conclusions".
    # We approximate total conclusions as: unique answers + loops + revisions (+ contradictions can be included, but they don't change final answer)
    x4_unique = pd.to_numeric(df[colmap["X4"]], errors="coerce").fillna(0)
    x5_loops  = pd.to_numeric(df[colmap["X5"]], errors="coerce").fillna(0)
    x6_contra = pd.to_numeric(df[colmap["X6"]], errors="coerce").fillna(0)
    x7_revise = pd.to_numeric(df[colmap["X7"]], errors="coerce").fillna(0)

    # Define total conclusions: unique + loops + revise.
    total_conclusions = (x4_unique + x5_loops + x7_revise).astype(float)
    total_conclusions = total_conclusions.replace(0, np.nan)

    x4_ratio_unique = (x4_unique / total_conclusions).fillna(1.0).clip(0, 1)
    x5_ratio_loops  = (x5_loops  / total_conclusions).fillna(0.0).clip(0, 1)
    x6_ratio_contra = (x6_contra / (x6_contra + 1e-9)).fillna(0.0) 
    x7_ratio_revise = (x7_revise / total_conclusions).fillna(0.0).clip(0, 1)

    # ---- Apply penalties ----
    p1 = f_x1_self_reflection(x1_rate)                   # [0,1]
    p2 = x2_rate.apply(f_x2_hesitation_rate_per_word)    # >=0, typically small
    p3 = x3_rate.apply(f_x3_logical_prog_rate_per_word)  # >=0, typically small
    p4 = f_x4_unique_conclusions_ratio(x4_ratio_unique)  # [0,1]
    p5 = f_x5_loops_ratio(x5_ratio_loops)                # [0,1]
    p6 = f_x6_contradict_ratio(x6_ratio_contra.clip(0,1))
    p7 = f_x7_revise_ratio(x7_ratio_revise)              # [0,1]

    # Final Overthinking Score = mean of 7 penalties; clip to [0,1]
    penalties = pd.DataFrame({
        "Penalty_X1_self_reflection": p1,
        "Penalty_X2_hesitation": p2,
        "Penalty_X3_logical_progression": p3,
        "Penalty_X4_unique_conclusions": p4,
        "Penalty_X5_loops": p5,
        "Penalty_X6_contradict_wo_revise": p6,
        "Penalty_X7_revise_wo_contradict": p7,
    })
    total_score = penalties.mean(axis=1).clip(0, 1)

    # Append to dataframe
    out = df.copy()
    out["X1_rate_per_sentence"] = x1_rate
    out["X2_rate_per_word"] = x2_rate
    out["X3_rate_per_word"] = x3_rate
    out["X4_ratio_unique"] = x4_ratio_unique
    out["X5_ratio_loops"]  = x5_ratio_loops
    out["X6_ratio_contradict"] = x6_ratio_contra.clip(0,1)
    out["X7_ratio_revise"] = x7_ratio_revise

    out = pd.concat([out, penalties], axis=1)
    out["TotalScore_0to1"] = total_score

    # Save Excel
    xlsx_path = outdir / "Overthinking_Scored.xlsx"
    out.to_excel(xlsx_path, index=False)

    # ---- Summaries & Figures ----
    def save_group_summary(by, name):
        if by not in out.columns:
            return
        g = out.groupby(by)["TotalScore_0to1"]
        summary = g.agg(["count","mean","std"]).reset_index()
        summary.to_csv(outdir / f"per_{name}_summary.csv", index=False)

        # bar with error bars (95% CI)
        n = g.count(); s = g.std(ddof=1); m = g.mean()
        ci = 1.96 * (s / np.sqrt(n.clip(lower=1)))
        fig, ax = plt.subplots(figsize=(6.4,3.4))
        ax.bar(m.index.astype(str), m.values, yerr=ci.values, edgecolor="black", linewidth=0.6)
        ax.set_ylabel("Mean Overthinking Score (0–1)")
        ax.set_title(f"Mean by {by}")
        plt.xticks(rotation=20)
        plt.tight_layout()
        fig.savefig(figdir / f"mean_by_{name}.png")
        plt.close(fig)

    save_group_summary("Model", "model")
    save_group_summary("Task", "task")

    # Distribution
    plt.figure(figsize=(6.4,3.4))
    sns.violinplot(y=out["TotalScore_0to1"], inner="quartile", color="#cfe3ff")
    plt.title("Distribution of Overthinking Score (0–1)")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(figdir / "distribution_overthinking_score.png")
    plt.close()

    # violin by model
    if "Model" in out.columns:
        plt.figure(figsize=(7.2,3.8))
        sns.violinplot(x="Model", y="TotalScore_0to1", data=out, inner="quartile", palette="pastel")
        plt.title("Overthinking Score by Model")
        plt.ylabel("Score (0–1)")
        plt.tight_layout()
        plt.savefig(figdir / "violin_by_model.png")
        plt.close()

    # violin by task
    if "Task" in out.columns:
        plt.figure(figsize=(7.2,3.8))
        sns.violinplot(x="Task", y="TotalScore_0to1", data=out, inner="quartile", palette="pastel")
        plt.title("Overthinking Score by Task")
        plt.ylabel("Score (0–1)")
        plt.tight_layout()
        plt.savefig(figdir / "violin_by_task.png")
        plt.close()

    print(f"Done.\n- Scored file: {xlsx_path}\n- Figures: {figdir}")


    # ---- Feature–Score Correlation ----
    import scipy.stats as stats

    # 1) Pick penalty columns and pretty labels
    penalty_cols = [
        "Penalty_X1_self_reflection",
        "Penalty_X2_hesitation",
        "Penalty_X3_logical_progression",
        "Penalty_X4_unique_conclusions",
        "Penalty_X5_loops",
        "Penalty_X6_contradict_wo_revise",
        "Penalty_X7_revise_wo_contradict",
    ]
    pretty_labels = {
        "Penalty_X1_self_reflection":     "X1: Self-reflection",
        "Penalty_X2_hesitation":          "X2: Hesitation words",
        "Penalty_X3_logical_progression": "X3: Logical progression",
        "Penalty_X4_unique_conclusions":  "X4: Unique conclusions",
        "Penalty_X5_loops":               "X5: Number of loops",
        "Penalty_X6_contradict_wo_revise":"X6: Contradict w/o revising",
        "Penalty_X7_revise_wo_contradict":"X7: Revise w/o contradicting",
    }

    # 2) Compute Spearman ρ against the total score
    rows = []
    for col in penalty_cols:
        rho, _ = stats.spearmanr(out[col], out["TotalScore_0to1"])
        rows.append({"Feature": col, "Label": pretty_labels[col], "rho": float(rho)})
    corr_df = pd.DataFrame(rows)

    # 3) Sort by absolute correlation 
    corr_df = corr_df.sort_values("rho", key=lambda s: s.abs(), ascending=True)

    # 4) Colors: blue for negative stabilizers, red for positive drivers
    def color_for(r):
        return "#2E86C1" if r < 0 else "#C0392B" 
    colors = [color_for(r) for r in corr_df["rho"]]

    # 5) Plot
    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    ax.barh(corr_df["Label"], corr_df["rho"], color=colors, edgecolor="none")
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)

    # Symmetric x-limits for balanced diverging view
    max_abs = max(0.01, float(np.max(np.abs(corr_df["rho"]))))
    ax.set_xlim(-1.1*max_abs, 1.1*max_abs)

    # Value annotations on bars
    for y, r in enumerate(corr_df["rho"]):
        x = r + (0.02 if r > 0 else -0.02) * max_abs
        ha = "left" if r > 0 else "right"
        ax.text(x, y, f"{r:.2f}", va="center", ha=ha, fontsize=9)

    ax.set_xlabel("Correlation with Overthinking Score (Spearman ρ)")
    ax.set_ylabel("")
    ax.set_title("Feature–Score Correlation (Spearman ρ)")

    plt.tight_layout()
    fig.savefig(figdir / "feature_score_correlation.png", dpi=300)
    plt.close(fig)

    # Save table 
    corr_df[["Label","rho"]].rename(columns={"rho":"Spearman_rho"}) \
        .to_csv(outdir / "feature_score_correlation.csv", index=False)



if __name__ == "__main__":
    main()
