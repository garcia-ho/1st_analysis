"""Small-sample utilities for the Phase I high-school report.

The module reuses the validated questionnaire codebook and scoring rules in
``functions.py``.  The high-school sample is intentionally used for
description and exploratory comparisons only.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .functions import (
    AI_EFA_ITEMS,
    SES_EFA_ITEMS_2DIM,
    add_mediator_composites,
    add_ses_space_house_variables,
    clean_text,
    cronbach_alpha,
    extract_leading_code,
    mediator_map,
    phase_i_schema,
    score_pre_ai_items,
    validate_unique_ids,
    rename_map,
)


PALETTE = {
    "navy": "#172554",
    "blue": "#2563EB",
    "cyan": "#06B6D4",
    "orange": "#F97316",
    "magenta": "#DB2777",
    "green": "#10B981",
    "slate": "#475569",
    "light": "#F1F5F9",
}

AI_FACTOR_LABELS = {
    "ai_understanding": "AI understanding",
    "ai_confidence": "AI confidence",
}

SES_FACTOR_LABELS = {
    "ses_education": "Parental education",
    "ses_resources": "Household resources",
}

MEDIATOR_LABELS = {
    "conceptual_exposure_score": "Conceptual exposure",
    "learning_ecology_score": "Learning support",
    "practical_ai_use_score": "Practical AI use",
    "language_load_score": "Language difficulty",
    "epistemic_stance_score": "Checking information",
}

OUTCOME_LABELS = {
    **AI_FACTOR_LABELS,
    **MEDIATOR_LABELS,
}

AI_ITEM_LABELS = {
    "ai_concept_data_bias_scored_num": "Recognises data bias",
    "ai_concept_blackbox_scored_num": "Recognises the black-box problem",
    "ai_concept_input_variation_scored_num": "Recognises input sensitivity",
    "ai_concept_prompt_wording_scored_num": "Recognises prompt wording effects",
    "ai_concept_social_ethics_scored_num": "Recognises social and ethical limits",
    "ai_ability_training_data_scored_num": "Can explain training data",
    "ai_ability_explainability_scored_num": "Can explain AI decisions",
    "ai_ability_input_sensitivity_scored_num": "Can manage input sensitivity",
    "ai_ability_prompting_scored_num": "Can write effective prompts",
    "ai_ability_social_ethics_scored_num": "Can address social and ethical issues",
}

AI_IDEA_PAIRS = {
    "Bias in AI training data": (
        "ai_concept_data_bias_scored_num",
        "ai_ability_training_data_scored_num",
    ),
    "Explaining AI decisions": (
        "ai_concept_blackbox_scored_num",
        "ai_ability_explainability_scored_num",
    ),
    "Sensitivity to input changes": (
        "ai_concept_input_variation_scored_num",
        "ai_ability_input_sensitivity_scored_num",
    ),
    "Effects of prompt wording": (
        "ai_concept_prompt_wording_scored_num",
        "ai_ability_prompting_scored_num",
    ),
    "Social and ethical risks": (
        "ai_concept_social_ethics_scored_num",
        "ai_ability_social_ethics_scored_num",
    ),
}


def set_report_style():
    """Apply a restrained, high-contrast style used across the report."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _forms_responses(raw):
    """Map the text-labelled school export to the shared Phase I schema."""
    starts = [
        "Create your study", "What is the highest", "What is the highest",
        "What is the approximate", "Which type of school", "Which type of housing",
        "How many people", "What was the approximate", "Did you have regular",
        "How would you describe", "Which language", "During this school year",
        "Have you ever", "An AI system is trained", "If I am deciding",
        "An AI system makes a decision", "If I am trying", "An AI system is used",
        "If an AI system gives", "When interacting", "If an AI system's response",
        "An AI system makes decisions", "If I am evaluating", "How often have",
        "How familiar", "How often did you interact", "How often did you experiment",
        "How often did you discuss", "To what extent", "How often did you rely",
        "How often did language", "How comfortable", "How often did you consider",
    ]
    headers = raw.columns[1:34]
    if (len(headers) != len(starts) or
            any(not h.startswith(p) for h, p in zip(headers, starts)) or
            not all(headers[i].endswith(str(i) + "?") for i in (1, 2))):
        raise ValueError("Check the order of the Forms questions before scoring")
    keys = list(rename_map)
    out = raw[headers].copy()
    out.columns = keys[:10] + ["languages"] + keys[14:]
    for key in keys[10:14]:
        out[key] = out.languages.str.contains(key.split("->")[1], regex=False).astype(int)
    out[keys[15]] = out[keys[15]].str.strip().map({"Yes": "1", "No": "0"})
    return out[keys]


def _parse_phase_i_files(paths, school_labels):
    """Load and parse Phase I files while preserving non-substantive missing codes."""
    if len(paths) != len(school_labels):
        raise ValueError("paths and school_labels must have the same length")

    parts = []
    for path, school in zip(paths, school_labels):
        raw = pd.read_csv(path, dtype=str)
        if "Create your study code" in raw:
            raw = _forms_responses(raw)
        _, rename = phase_i_schema(raw.columns, context=f"High school {school}")
        part = raw.rename(columns=rename).copy()
        part["school"] = str(school)
        part["source_file"] = Path(path).name
        parts.append(part)

    df = pd.concat(parts, ignore_index=True, sort=False)
    df["id"] = df.id.str.strip().str.upper()
    df["id"] = validate_unique_ids(df, "id", context="Combined high-school Phase I")

    for col in df.columns:
        df[col] = df[col].map(clean_text)

    non_extract = {
        "id",
        "school",
        "source_file",
        "ses_lang_cantonese",
        "ses_lang_mandarin",
        "ses_lang_english",
        "ses_lang_other",
    }
    for col in df.columns:
        if col not in non_extract:
            df[f"{col}_num"] = df[col].apply(extract_leading_code)

    for col in [
        "ses_lang_cantonese",
        "ses_lang_mandarin",
        "ses_lang_english",
        "ses_lang_other",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Code 7 means "Not applicable" for parent education.  It is missing
    # information, not a higher education level.
    for col in ["ses_parent1_edu_num", "ses_parent2_edu_num"]:
        df[col] = df[col].where(df[col].between(1, 6))

    df = score_pre_ai_items(df)
    df["ai_lit_score"] = df[list(AI_EFA_ITEMS)].mean(axis=1)

    # Apply the canonical directions without estimating a high-school-only
    # z-score index.  Higher values consistently mean more resources.
    df["ses_device_access_scored_num"] = 4 - df["ses_device_access_num"]
    df["ses_internet_quality_scored_num"] = 5 - df["ses_internet_quality_num"]
    df["ses_financial_constraint_scored_num"] = 5 - df["ses_financial_constraint_num"]

    df = add_mediator_composites(df, mediator_map)
    df = add_ses_space_house_variables(df)
    df["prior_ai_course"] = df["ai_course_taken_num"].map({0: "No", 1: "Yes"})
    return df


HS_SES = [c for c in SES_EFA_ITEMS_2DIM if c != "ses_school_type_ord"]


def score_school_sample(df):
    """Use only complete family profiles within the selected sample."""
    g = df.dropna(subset=HS_SES).copy()
    g["ses_education"] = g[HS_SES[:2]].mean(axis=1)
    resources = g[HS_SES[2:]]
    scaled = (resources - resources.mean()) / resources.std(ddof=0).replace(0, 1)
    g["ses_resources"] = scaled.mean(axis=1)
    for key in SES_FACTOR_LABELS:
        # Round before ranking to keep ties together after floating-point operations.
        g[key] = g[key].round(10)
        g[key + "_group"] = np.where(g[key] <= g[key].median(), "Lower", "Higher")
    return g


def prepare_hs_analysis(
    paths=("datasets/HS/AI_Lit_Invitous_I.csv", "datasets/HS/AI_Lit_STTSS_I.csv"),
    school_labels=("Invictus", "STTSS"),
):
    """Return scored questionnaires and complete family profiles."""
    df = _parse_phase_i_files(paths, school_labels)
    for key, cols in zip(AI_FACTOR_LABELS, [AI_EFA_ITEMS[:5], AI_EFA_ITEMS[5:]]):
        df[key] = df[list(cols)].mean(axis=1, skipna=False)
    return df, score_school_sample(df)


def sample_overview(df):
    """Create a compact sample overview table."""
    rows = [
        ("All responses", int(len(df))),
        ("Complete SES profiles", int(df[HS_SES].notna().all(axis=1).sum())),
        ("Prior AI course: yes", int(df["ai_course_taken_num"].eq(1).sum())),
        ("Prior AI course: no", int(df["ai_course_taken_num"].eq(0).sum())),
    ]
    for school, n in df["school"].value_counts().items():
        rows.append((f"{school} responses", int(n)))
    return pd.DataFrame(rows, columns=["Measure", "Count"])


def construct_descriptives(df):
    """Descriptive statistics for the two AI factors and retained mediators."""
    columns = list(AI_FACTOR_LABELS) + list(MEDIATOR_LABELS)
    out = (
        df[columns]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .T.reset_index()
        .rename(columns={"index": "measure", "count": "n", "std": "sd"})
    )
    out["Measure"] = out["measure"].map(OUTCOME_LABELS)
    return out[["measure", "Measure", "n", "mean", "sd", "median", "min", "max"]]


def ai_item_profile(df):
    """Rank scored AI-literacy items from lowest to highest mean."""
    rows = []
    conceptual = set(list(AI_EFA_ITEMS)[:5])
    for col in AI_EFA_ITEMS:
        values = df[col].dropna()
        sem = values.std(ddof=1) / np.sqrt(len(values))
        ci = stats.t.ppf(0.975, max(len(values) - 1, 1)) * sem
        rows.append(
            {
                "item": col,
                "Item": AI_ITEM_LABELS[col],
                "Dimension": "AI understanding" if col in conceptual else "AI confidence",
                "n": len(values),
                "mean": values.mean(),
                "ci_low": values.mean() - ci,
                "ci_high": values.mean() + ci,
            }
        )
    return pd.DataFrame(rows).sort_values("mean").reset_index(drop=True)


def ai_idea_consistency(df):
    """Check whether the two scored questions within each AI idea move together."""
    rows = []
    for idea, pair in AI_IDEA_PAIRS.items():
        rows.append(
            {
                "Big Idea": idea,
                "Cronbach alpha": cronbach_alpha(df[list(pair)]),
                "Complete pairs": int(df[list(pair)].dropna().shape[0]),
            }
        )
    return pd.DataFrame(rows)


def _hedges_g(higher, lower):
    higher = np.asarray(pd.Series(higher).dropna(), dtype=float)
    lower = np.asarray(pd.Series(lower).dropna(), dtype=float)
    n1, n0 = len(higher), len(lower)
    if n1 < 2 or n0 < 2:
        return np.nan, np.nan, np.nan
    pooled = np.sqrt(
        ((n1 - 1) * np.var(higher, ddof=1) + (n0 - 1) * np.var(lower, ddof=1))
        / (n1 + n0 - 2)
    )
    if pooled == 0:
        return np.nan, np.nan, np.nan
    d = (np.mean(higher) - np.mean(lower)) / pooled
    correction = 1 - 3 / (4 * (n1 + n0) - 9)
    g = correction * d
    se = np.sqrt((n1 + n0) / (n1 * n0) + (g**2) / (2 * (n1 + n0 - 2)))
    return g, g - 1.96 * se, g + 1.96 * se


def compare_ses_groups(df):
    """Welch comparisons for seven outcomes across each median-based SES split."""
    outcomes = list(AI_FACTOR_LABELS) + list(MEDIATOR_LABELS)
    rows = []
    for factor, factor_label in SES_FACTOR_LABELS.items():
        group_col = f"{factor}_group"
        for outcome in outcomes:
            higher = df.loc[df[group_col].eq("Higher"), outcome].dropna()
            lower = df.loc[df[group_col].eq("Lower"), outcome].dropna()
            test = stats.ttest_ind(higher, lower, equal_var=False, nan_policy="omit")
            diff = higher.mean() - lower.mean()
            se = np.sqrt(higher.var(ddof=1) / len(higher) + lower.var(ddof=1) / len(lower))
            dof_num = (higher.var(ddof=1) / len(higher) + lower.var(ddof=1) / len(lower)) ** 2
            dof_den = (
                (higher.var(ddof=1) / len(higher)) ** 2 / (len(higher) - 1)
                + (lower.var(ddof=1) / len(lower)) ** 2 / (len(lower) - 1)
            )
            dof = dof_num / dof_den if dof_den > 0 else np.nan
            critical = stats.t.ppf(0.975, dof) if np.isfinite(dof) else np.nan
            g, g_low, g_high = _hedges_g(higher, lower)
            rows.append(
                {
                    "ses_factor": factor,
                    "SES dimension": factor_label,
                    "outcome": outcome,
                    "Outcome": OUTCOME_LABELS[outcome],
                    "n_lower": len(lower),
                    "n_higher": len(higher),
                    "mean_lower": lower.mean(),
                    "mean_higher": higher.mean(),
                    "difference": diff,
                    "difference_ci_low": diff - critical * se,
                    "difference_ci_high": diff + critical * se,
                    "welch_t": test.statistic,
                    "p_value": test.pvalue,
                    "hedges_g": g,
                    "g_ci_low": g_low,
                    "g_ci_high": g_high,
                }
            )
    out = pd.DataFrame(rows)
    out["p_bh"] = out.groupby("ses_factor")["p_value"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    return out


def continuous_associations(df):
    """Spearman associations using the full range of family scores."""
    outcomes = list(AI_FACTOR_LABELS) + list(MEDIATOR_LABELS)
    rows = []
    for factor, factor_label in SES_FACTOR_LABELS.items():
        for outcome in outcomes:
            d = df[[factor, outcome]].dropna()
            rho, p_value = stats.spearmanr(d[factor], d[outcome])
            rows.append(
                {
                    "ses_factor": factor,
                    "SES dimension": factor_label,
                    "outcome": outcome,
                    "Outcome": OUTCOME_LABELS[outcome],
                    "n": len(d),
                    "rho": rho,
                    "p_value": p_value,
                }
            )
    out = pd.DataFrame(rows)
    out["p_bh"] = out.groupby("ses_factor")["p_value"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    return out


def prior_course_fisher_tests(df):
    """Fisher exact tests for prior AI-course prevalence across SES groups."""
    rows = []
    for factor, factor_label in SES_FACTOR_LABELS.items():
        group_col = f"{factor}_group"
        table = pd.crosstab(df[group_col], df["ai_course_taken_num"]).reindex(
            index=["Lower", "Higher"], columns=[0, 1], fill_value=0
        )
        odds_ratio, p_value = stats.fisher_exact(table.values)
        rows.append(
            {
                "SES dimension": factor_label,
                "lower_prior_course": int(table.loc["Lower", 1]),
                "lower_total": int(table.loc["Lower"].sum()),
                "higher_prior_course": int(table.loc["Higher", 1]),
                "higher_total": int(table.loc["Higher"].sum()),
                "odds_ratio": odds_ratio,
                "p_value": p_value,
            }
        )
    return pd.DataFrame(rows)


def plot_analysis_workflow():
    """Conceptual pathway only. All measurements were made at one time."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    labels = ["C. Family background\n\nParental education\nHousehold resources",
              "B. Potential mediators\n\n" + "\n".join(MEDIATOR_LABELS.values()),
              "A. AI literacy\n\nUnderstanding\nConfidence"]
    for x, label in zip([.15, .5, .85], labels):
        ax.text(x, .5, label, ha="center", va="center", color=PALETTE["navy"],
                bbox=dict(boxstyle="round,pad=.8", fc=PALETTE["light"], ec="none"))
    for x in [.29, .64]:
        ax.annotate("", xy=(x+.07, .5), xytext=(x, .5), arrowprops=dict(arrowstyle="->"))
    return fig


def plot_preprocessing_flowchart(consistency=None):
    fig = plot_analysis_workflow()
    fig.suptitle("Questionnaire blocks and proposed relationships")
    return fig


def plot_score_construction_tree(consistency=None):
    return plot_preprocessing_flowchart(consistency)


def plot_overview(df):
    """Show sample composition and prior AI-course exposure."""
    set_report_style()
    fig = plt.figure(figsize=(10.8, 5.2))
    grid = fig.add_gridspec(2, 4, height_ratios=[0.8, 1.2], hspace=0.35, wspace=0.5)
    cards = [
        (str(len(df)), "students analysed", PALETTE["navy"]),
        (str(df["ses_education"].notna().sum()), "complete SES profiles", PALETTE["blue"]),
        (str(df["ai_course_taken_num"].eq(1).sum()), "with prior AI course", PALETTE["magenta"]),
        (str(df["ai_course_taken_num"].eq(0).sum()), "without prior AI course", PALETTE["cyan"]),
    ]
    for i, (value, label, color) in enumerate(cards):
        ax = fig.add_subplot(grid[0, i])
        ax.set_facecolor(color)
        ax.text(0.5, 0.60, value, ha="center", va="center", fontsize=25, fontweight="bold", color="white")
        ax.text(0.5, 0.23, label, ha="center", va="center", fontsize=9, color="white")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    ax_school = fig.add_subplot(grid[1, :2])
    school_counts = df["school"].value_counts().sort_values()
    ax_school.barh(school_counts.index, school_counts.values, color=[PALETTE["orange"], PALETTE["blue"]])
    for y, value in enumerate(school_counts.values):
        ax_school.text(value + 0.25, y, str(value), va="center", fontweight="bold")
    ax_school.set_title("Responses by school", loc="left")
    ax_school.set_xlabel("Students")
    ax_school.set_xlim(0, max(school_counts.values) + 3)
    sns.despine(ax=ax_school, left=True)

    ax_course = fig.add_subplot(grid[1, 2:])
    course_counts = df["prior_ai_course"].value_counts().reindex(["No", "Yes"])
    ax_course.bar(course_counts.index, course_counts.values, color=[PALETTE["cyan"], PALETTE["magenta"]], width=0.55)
    for x, value in enumerate(course_counts.values):
        ax_course.text(x, value + 0.25, str(value), ha="center", fontweight="bold")
    ax_course.set_title("Prior AI-course experience", loc="left")
    ax_course.set_ylabel("Students")
    ax_course.set_ylim(0, max(course_counts.values) + 3)
    sns.despine(ax=ax_course)
    fig.suptitle("Who took part?", x=0.02, ha="left", fontsize=17, fontweight="bold", color=PALETTE["navy"])
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


def _raincloud(ax, data, x, y, order, colors):
    sns.violinplot(data=data, x=x, y=y, order=order, palette=colors, inner=None, cut=0, linewidth=0, alpha=0.35, ax=ax)
    sns.boxplot(
        data=data,
        x=x,
        y=y,
        order=order,
        width=0.22,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": PALETTE["navy"], "linewidth": 1.2},
        medianprops={"color": PALETTE["navy"], "linewidth": 1.6},
        whiskerprops={"color": PALETTE["navy"]},
        capprops={"color": PALETTE["navy"]},
        ax=ax,
    )
    sns.stripplot(data=data, x=x, y=y, order=order, color=PALETTE["navy"], alpha=0.72, jitter=0.13, size=4, ax=ax)


def plot_overall_distributions(df):
    """Show the two AI scores and five mediator score distributions."""
    set_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 2.5]})

    ai_long = df[list(AI_FACTOR_LABELS)].melt(var_name="measure", value_name="score").dropna()
    ai_long["Measure"] = ai_long["measure"].map(AI_FACTOR_LABELS)
    _raincloud(
        axes[0],
        ai_long,
        "Measure",
        "score",
        list(AI_FACTOR_LABELS.values()),
        [PALETTE["blue"], PALETTE["orange"]],
    )
    axes[0].axhline(3, color=PALETTE["slate"], linestyle="--", linewidth=1)
    axes[0].set_ylim(0.8, 5.2)
    axes[0].set_title("AI literacy", loc="left")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean item score (1-5)")
    axes[0].tick_params(axis="x", rotation=12)

    med_long = df[list(MEDIATOR_LABELS)].melt(var_name="measure", value_name="score").dropna()
    med_long["Measure"] = med_long["measure"].map(MEDIATOR_LABELS)
    _raincloud(
        axes[1],
        med_long,
        "Measure",
        "score",
        list(MEDIATOR_LABELS.values()),
        [PALETTE["cyan"], PALETTE["magenta"], PALETTE["green"]],
    )
    axes[1].axhline(3, color=PALETTE["slate"], linestyle="--", linewidth=1)
    axes[1].set_title("Learning experiences", loc="left")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Mean item score (1-5)")
    axes[1].set_ylim(0.8, 5.2)
    axes[1].tick_params(axis="x", rotation=28)
    fig.suptitle("Overall score distributions", x=0.02, ha="left", fontsize=17, fontweight="bold", color=PALETTE["navy"])
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    return fig


def plot_ai_item_profile(profile):
    """Plot ranked AI-literacy item means with 95% confidence intervals."""
    set_report_style()
    ordered = profile.sort_values("mean")
    colors = ordered["Dimension"].map(
        {"AI understanding": PALETTE["blue"], "AI confidence": PALETTE["orange"]}
    )
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    y = np.arange(len(ordered))
    ax.hlines(y, 1, ordered["mean"], color=colors, linewidth=5, alpha=0.35)
    ax.errorbar(
        ordered["mean"],
        y,
        xerr=[ordered["mean"] - ordered["ci_low"], ordered["ci_high"] - ordered["mean"]],
        fmt="none",
        ecolor=PALETTE["slate"],
        elinewidth=1.2,
        capsize=3,
        zorder=2,
    )
    ax.scatter(ordered["mean"], y, c=colors, s=85, edgecolor="white", linewidth=1.2, zorder=3)
    ax.axvline(3, linestyle="--", color=PALETTE["slate"], linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ordered["Item"])
    ax.set_xlim(1, 5)
    ax.set_xlabel("Mean scored response (1-5; higher is better)")
    ax.set_title("Where students feel strongest and weakest", loc="left", color=PALETTE["navy"])
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["blue"], markersize=8, label="AI understanding"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["orange"], markersize=8, label="AI confidence"),
    ]
    ax.legend(handles=handles, loc="lower right")
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


def plot_ses_group_comparisons(df):
    """Compare all seven outcomes across the two SES groupings."""
    set_report_style()
    outcomes = list(AI_FACTOR_LABELS) + list(MEDIATOR_LABELS)
    zdata = df.copy()
    for outcome in outcomes:
        sd = zdata[outcome].std(ddof=0)
        zdata[outcome] = (zdata[outcome] - zdata[outcome].mean()) / sd

    fig, axes = plt.subplots(2, len(outcomes), figsize=(16, 6.0), sharey=True)
    for row, (factor, factor_label) in enumerate(SES_FACTOR_LABELS.items()):
        group_col = f"{factor}_group"
        for col, outcome in enumerate(outcomes):
            ax = axes[row, col]
            plot_data = zdata[[group_col, outcome]].dropna()
            _raincloud(
                ax,
                plot_data,
                group_col,
                outcome,
                ["Lower", "Higher"],
                [PALETTE["cyan"], PALETTE["magenta"]],
            )
            ax.axhline(0, color=PALETTE["slate"], linestyle="--", linewidth=0.8)
            ax.set_title(OUTCOME_LABELS[outcome], fontsize=10.5)
            ax.set_xlabel("")
            if col == 0:
                ax.set_ylabel(f"{factor_label}\nStandardised score")
            else:
                ax.set_ylabel("")
            ax.tick_params(axis="x", labelrotation=25, labelsize=10)
    fig.suptitle("Outcome distributions in lower and higher SES groups", x=0.02, ha="left", fontsize=16, fontweight="bold", color=PALETTE["navy"])
    fig.text(0.02, 0.01, "Groups split at the median of each family score; each dot is one student.", fontsize=9, color=PALETTE["slate"])
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    return fig


def plot_effect_sizes(results):
    """Forest plot of Hedges g for higher versus lower SES groups."""
    set_report_style()
    order = list(OUTCOME_LABELS.values())
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), sharey=True)
    for ax, (factor, factor_label) in zip(axes, SES_FACTOR_LABELS.items()):
        part = results.loc[results["ses_factor"].eq(factor)].set_index("Outcome").loc[order]
        y = np.arange(len(part))[::-1]
        colors = [PALETTE["blue"] if name in AI_FACTOR_LABELS.values() else PALETTE["green"] for name in part.index]
        ax.axvline(0, color=PALETTE["slate"], linewidth=1)
        ax.errorbar(
            part["hedges_g"],
            y,
            xerr=[part["hedges_g"] - part["g_ci_low"], part["g_ci_high"] - part["hedges_g"]],
            fmt="none",
            ecolor=PALETTE["slate"],
            capsize=3,
            linewidth=1.3,
        )
        ax.scatter(part["hedges_g"], y, c=colors, s=80, edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(part.index)
        ax.set_xlim(-1.8, 1.8)
        ax.set_xlabel("Hedges g: higher SES minus lower SES")
        ax.set_title(factor_label, loc="left")
        ax.axvspan(-0.2, 0.2, color=PALETTE["light"], zorder=0)
    fig.suptitle("Estimated SES group differences", x=0.02, ha="left", fontsize=16, fontweight="bold", color=PALETTE["navy"])
    fig.text(0.02, 0.01, "Positive values favour the higher-SES group. Wide intervals reflect the small sample.", fontsize=9, color=PALETTE["slate"])
    fig.tight_layout(rect=[0, 0.05, 1, 0.91])
    return fig


def plot_association_matrix(associations):
    """Bubble heatmap for continuous SES-outcome Spearman associations."""
    set_report_style()
    matrix = associations.pivot(index="Outcome", columns="SES dimension", values="rho")
    matrix = matrix.loc[list(OUTCOME_LABELS.values()), list(SES_FACTOR_LABELS.values())]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for y, outcome in enumerate(matrix.index):
        for x, factor in enumerate(matrix.columns):
            value = matrix.loc[outcome, factor]
            color = PALETTE["magenta"] if value >= 0 else PALETTE["cyan"]
            ax.scatter(x, y, s=420 + 1150 * abs(value), color=color, alpha=0.82, edgecolor="white", linewidth=1.2)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=10, ha="center")
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.invert_yaxis()
    ax.set_xlim(-0.6, len(matrix.columns) - 0.4)
    ax.set_ylim(len(matrix.index) - 0.4, -0.6)
    ax.set_title("Continuous SES-outcome patterns", loc="left", color=PALETTE["navy"])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def compact_test_table(results):
    """Return a reader-facing table with one row per SES dimension and outcome."""
    out = results.copy()
    out["Higher - lower"] = out["difference"].map(lambda value: f"{value:+.2f}")
    out["Effect size"] = out["hedges_g"].map(lambda value: f"{value:+.2f}")
    out["BH p"] = out["p_bh"].map(lambda value: f"{value:.3f}")
    return out[["SES dimension", "Outcome", "Higher - lower", "Effect size", "BH p"]]

