"""Rebuild both cohorts from the questionnaire exports. No participant rows are saved."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from . import functions as f
from . import functions_HS as hs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
HKU = DATA / "HKU_26"
SCHOOLS = ["Invictus", "STTSS"]
AI = list(f.AI_EFA_ITEMS)
MED = [m + "_score" for m in f.mediator_map]
KEEP = [MED[i] for i in (1, 3, 4)]  # Prespecified university pathways only.
FACT = list(hs.AI_FACTOR_LABELS)
SES = list(hs.SES_FACTOR_LABELS)
PRIOR = "ai_course_taken_num"
OUT = ["Understanding", "Confidence"]
EXP = ["Concept exposure", "Practical use", "Learning support", "Language difficulty", "Checking information"]
TOPICS = ["Training data", "AI reasoning", "Input changes", "Prompt wording", "Social impact"]
POST = ["AI Perception 1", "AI Perception 2", "AI Representation 1",
        "AI Representation 2", "AI Conceptual", "AI Conceptual 2", "AI Interaction 1",
        "AI Interaction 2", "AI Societal Impact 1", "AI Societal Impact 2"]
# Phase_II_Questionnaire.pdf labels question 6 (removing sensitive attributes)
# reverse-keyed. The 2025 forward key is retained only for sensitivity analysis.
REVERSE = {1, 3, 5, 6, 7, 9}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate(d):
    cols = AI + sum(f.mediator_map.values(), [])
    check(d[cols].isin(range(1, 6)).all().all(), "Missing or invalid AI/mediator response")
    check(d[PRIOR].isin([0, 1]).all(), "Invalid prior experience")
    for i, label in enumerate(OUT):
        d[label] = d[AI[5*i:5*i+5]].mean(axis=1)
    return d


def z(x):
    return (x - x.mean()) / x.std(ddof=0)


def split(x):
    """Keep ties together at the median."""
    return np.where(x <= x.median(), "Lower", "Higher")


def schools():
    paths = [DATA / "HS" / name for name in ["AI_Lit_Invitous_I.csv", "AI_Lit_STTSS_I.csv"]]
    data, _ = hs.prepare_hs_analysis(paths, SCHOOLS)
    validate(data)
    results = {}
    for name in SCHOOLS + ["Combined"]:
        d = (data if name == "Combined" else data.loc[data.school == name]).copy()
        g = hs.score_school_sample(d)
        check(all(g[col + "_group"].value_counts().reindex(["Lower", "Higher"], fill_value=0).min() >= 2
                  for col in SES),
              "Insufficient students for group comparisons")
        results[name] = (d, g, hs.compare_ses_groups(g), hs.continuous_associations(g),
                         hs.prior_course_fisher_tests(g))
    return results


def post_items(path, start=0):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    keys = [f"Q{i:02d}_{name}" for i, name in enumerate(POST, start)]
    f.validate_item_order(raw.columns, keys)
    values = raw[keys].applymap(f.extract_leading_code)
    check(values.isin(range(1, 6)).all().all(), "Invalid post response")
    out = pd.DataFrame({"id": raw.Q00_Identification.str.strip().str.upper()})
    for spec in f.AI_ITEM_CODEBOOK:
        j = spec["post_position"]
        check(spec["post_source"].split("_", 1)[1] == POST[j-1], "Post domain mismatch")
        x = values.iloc[:, j-1]
        out[spec["post_scored"]] = 6 - x if j in REVERSE else x
    return out


OFFERINGS = {
    2025: (DATA, {"1111": "AI_Lit_follow_1111_25.csv", "1204": "AI_Lit_follow_1204_25.csv"}),
    2026: (HKU, {"1111": "AI_Lit_Que_1111_II.csv", "1201": "AI_Lit_Que_1201_26_II.csv"}),
}
COHORTS = [f"{year} / {course}" for year, (_, files) in OFFERINGS.items() for course in files]
CONTROLS = ["offering_" + str(i) for i in range(1, len(COHORTS))]


def university(years=(2025, 2026)):
    """Score the combined raw intake and link on year, course and study code."""
    baselines, posts = [], []
    for year in years:
        folder, files = OFFERINGS[year]
        paths = [folder / f"AI_Lit_Que_{c}_{year % 100}.csv" for c in files]
        raw, _ = f.prepare_dataset(*paths, course_labels=list(files))
        baselines.append(raw.assign(year=year))
        for course, file in files.items():
            follow = post_items(folder / file, start=int(year == 2025))
            posts.append(follow.assign(year=year, course=course))

    pre = pd.concat(baselines, ignore_index=True)
    post = pd.concat(posts, ignore_index=True)
    pre.id = pre.id.str.strip().str.upper()
    f.validate_unique_ids(pre, "id", context="Pooled baseline")
    # Replace all within-intake SES scores with scores from the raw pooled items.
    pre, _, _ = f.score_ses_index(pre)
    pre = validate(f.add_mediator_composites(f.add_ses_space_house_variables(pre), f.mediator_map))
    pre["SES"] = z(pre.ses_index)
    for frame in (pre, post):
        frame["offering"] = frame.year.astype(str) + " / " + frame.course
    for key, label in zip(CONTROLS, COHORTS[1:]):
        pre[key] = pre.offering.eq(label).astype(int)
    usable = post[post.id.ne("")].copy()
    keys = ["year", "course", "id"]
    check(not usable.duplicated(keys).any(), "Nonunique study code in course and year")
    pairs = pre.merge(usable.drop(columns="offering"), on=keys, validate="1:1")
    pre["paired"] = pre.id.isin(pairs.id)
    for i, label in enumerate(OUT):
        items = list(f.AI_EFA_ITEMS_POST)[5*i:5*i+5]
        pairs[label+" post"] = pairs[items].mean(axis=1)
        pairs[label+" gain"] = (pairs[label+" post"] - pairs[label]).round(8)
    sixth = pairs[AI[5]+"_post"]
    pairs["forward"] = (pairs["Confidence gain"] + (6 - 2*sixth)/5).round(8)
    pairs["without6"] = (pairs[[x+"_post" for x in AI[6:]]].mean(axis=1)
                         - pairs[AI[6:]].mean(axis=1)).round(8)
    # Identify factor order by anchor items, not by variance rank.
    for cols, k, labels in [(AI, 5, FACT), (list(f.SES_EFA_ITEMS_2DIM), 2, SES)]:
        model, _, load, _ = f.fit_efa(pre, "Combined", cols)
        anchors = np.array([load.iloc[:k].mean(), load.iloc[k:].mean()])
        order = np.abs(anchors).argmax(axis=1)
        check(len(set(order)) == 2, "Review ambiguous EFA loadings")
        signs = np.sign(anchors[[0, 1], order])
        def project(frame):
            return model.transform(frame)[:, order] * signs
        pre[labels] = project(pre[cols])
        pairs[labels] = project(pairs[cols])
        if labels == FACT:
            transformed = pairs[list(f.AI_EFA_ITEMS_POST)].copy()
            transformed.columns = AI
            pairs["post_u"], pairs["post_c"] = project(transformed).T
            pairs["gain_u"], pairs["gain_c"] = (pairs[["post_u", "post_c"]].values -
                                                pairs[FACT].values).T
    return pre, post, pairs


def adjusted(p, method="fdr_bh"):
    return multipletests(p, method=method)[1]


def partial_corr_one(df, x, y, controls):
    sub = df[[x, y] + controls].dropna().copy()

    if len(controls) == 0:
        r, p = stats.pearsonr(sub[x], sub[y])
        return r, p, len(sub)

    Xc = sm.add_constant(sub[controls])

    model_x = sm.OLS(sub[x], Xc).fit()
    model_y = sm.OLS(sub[y], Xc).fit()

    resid_x = model_x.resid
    resid_y = model_y.resid

    r = stats.pearsonr(resid_x, resid_y).statistic
    degrees_freedom = len(sub) - len(controls) - 2
    if degrees_freedom <= 0 or not np.isfinite(r):
        p = np.nan
    elif np.isclose(abs(r), 1.0):
        p = 0.0
    else:
        t_stat = r * np.sqrt(degrees_freedom / (1 - r**2))
        p = 2 * stats.t.sf(abs(t_stat), df=degrees_freedom)
    return r, p, len(sub)

def partial_corr_matrix(df, vars):
    dat = df[vars].dropna().copy()

    p = len(vars)
    est = pd.DataFrame(np.eye(p), index=vars, columns=vars, dtype=float)
    pval = pd.DataFrame(np.zeros((p, p)), index=vars, columns=vars, dtype=float)
    nmat = pd.DataFrame(np.full((p, p), len(dat)), index=vars, columns=vars, dtype=float)

    for i, x in enumerate(vars):
        for j, y in enumerate(vars):
            if i >= j:
                continue

            controls = [v for v in vars if v not in [x, y]]
            r, p, n = partial_corr_one(dat, x, y, controls)

            est.loc[x, y] = r
            est.loc[y, x] = r
            pval.loc[x, y] = p
            pval.loc[y, x] = p
            nmat.loc[x, y] = n
            nmat.loc[y, x] = n

    return {
        "estimate": est,
        "p_value": pval,
        "n": nmat,
        "data": dat
    }

def partial_corr_table(pc_obj, upper_only=True):

    est = pc_obj["estimate"]
    pval = pc_obj["p_value"]
    nmat = pc_obj["n"]

    rows = []
    vars = list(est.index)

    for i, v1 in enumerate(vars):
        for j, v2 in enumerate(vars):
            if upper_only and i >= j:
                continue
            if not upper_only and i == j:
                continue

            rows.append({
                "var1": v1,
                "var2": v2,
                "partial_r": est.loc[v1, v2],
                "p_value": pval.loc[v1, v2],
                "n": nmat.loc[v1, v2],
            })

    return pd.DataFrame(rows)

# multiple testing correction
def adjust_partial_corr_p(pc_table, method="fdr_bh", alpha=0.05):
    out = pc_table.copy()

    reject, p_adj, _, _ = multipletests(out["p_value"], alpha=alpha, method=method)

    out["p_adj"] = p_adj
    out["sig"] = reject
    return out


def network(data, cols):
    check(len(data) > len(cols) and np.linalg.matrix_rank(data[cols].corr()) == len(cols),
          "Too few complete rows or collinear network")
    pc = partial_corr_matrix(data, cols)
    edges = adjust_partial_corr_p(partial_corr_table(pc)).sort_values("p_adj")
    return pc["estimate"], edges.sort_values(["p_adj", "p_value"])


def interval(x):
    half = stats.t.ppf(.975, len(x)-1) * stats.sem(x)
    return x.mean()-half, x.mean()+half


def change(d, key):
    x = d[key]
    return [x.mean(), *interval(x), x.mean()/x.std(), stats.ttest_1samp(x, 0).pvalue,
            stats.wilcoxon(x, alternative="greater", method="approx").pvalue]


def contrast(hi, lo):
    a, b = hi.var()/len(hi), lo.var()/len(lo)
    df = (a+b)**2 / (a*a/(len(hi)-1) + b*b/(len(lo)-1))
    half = stats.t.ppf(.975, df)*np.sqrt(a+b)
    diff = hi.mean()-lo.mean()
    return [diff, diff-half, diff+half, hs._hedges_g(hi, lo)[0],
            stats.ttest_ind(hi, lo, equal_var=False).pvalue]


def model(d, y, x, controls):
    fit = sm.OLS(d[y], sm.add_constant(d[[x]+controls])).fit(cov_type="HC3", use_t=True)
    return [fit.params[x], *fit.conf_int().loc[x], fit.pvalues[x]]


def pathways(pre, draws=5000):
    """Pooled baseline parallel path products, nonparametric student resampling."""
    cols = ["SES"] + CONTROLS + KEEP + OUT
    start = 2 + len(CONTROLS)
    end = start + len(KEEP)
    x = np.column_stack([np.ones(len(pre)), pre[cols].values])
    def products(a):
        first = np.linalg.lstsq(a[:, :start], a[:, start:end], rcond=None)[0][1]
        second = np.linalg.lstsq(a[:, :end], a[:, end:], rcond=None)[0][start:]
        return (first[:, None]*second).T.ravel()
    rng = np.random.default_rng(2026)
    sims = np.array([products(x[r]) for r in rng.integers(len(x), size=(draws, len(x)))])
    low, high = np.percentile(sims, [2.5, 97.5], axis=0)
    tail = np.minimum((sims <= 0).sum(0), (sims >= 0).sum(0))
    return np.column_stack([products(x), low, high, adjusted(np.minimum(1, 2*(tail+1)/(draws+1)))])
