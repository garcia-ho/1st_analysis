from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .functions import (
    AI_ITEM_CODEBOOK,
    AI_EFA_ITEMS,
    SES_INDEX_ITEMS,
    compare_ai_literacy_by_prior_course,
    filter_prior_ai_course,
    prepare_dataset,
    score_pre_ai_items,
    validate_item_order,
    validate_score_range,
    validate_unique_ids,
)
from .analysis import REVERSE, university


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
BASELINE_FILES = (DATA / "AI_Lit_Que_1111_25.csv", DATA / "AI_Lit_Que_1204_25.csv")
BASELINE_26_FILES = tuple(DATA / "HKU_26" / f"AI_Lit_Que_{c}_26.csv" for c in ("1111", "1201"))
FOLLOWUP_FILES = (DATA / "AI_Lit_follow_1111_25.csv", DATA / "AI_Lit_follow_1204_25.csv")


def test_raw_item_order_matches_codebook():
    expected_pre = [row["pre_source"] for row in AI_ITEM_CODEBOOK]
    expected_post = [
        row["post_source"]
        for row in sorted(AI_ITEM_CODEBOOK, key=lambda row: row["post_position"])
    ]

    for path in BASELINE_FILES:
        columns = pd.read_csv(path, nrows=0).columns
        validate_item_order(columns, expected_pre, context=path.name)

    for path in FOLLOWUP_FILES:
        columns = pd.read_csv(path, nrows=0).columns
        validate_item_order(columns, expected_post, context=path.name)
        assert list(columns[1:]) == expected_post


def test_reverse_key_and_score_ranges():
    reverse_positions = {
        row["post_position"] for row in AI_ITEM_CODEBOOK if row["reverse"]
    }
    assert reverse_positions == {1, 3, 5, 7, 9}
    assert REVERSE == reverse_positions | {6}

    synthetic = pd.DataFrame(
        {row["pre_numeric"]: [1.0, 5.0] for row in AI_ITEM_CODEBOOK}
    )
    scored = score_pre_ai_items(synthetic)
    for row in AI_ITEM_CODEBOOK:
        expected = [5.0, 1.0] if row["reverse"] else [1.0, 5.0]
        assert scored[row["pre_scored"]].tolist() == expected

    with pytest.raises(ValueError, match="outside"):
        validate_score_range(pd.Series([0, 3, 6]), 1, 5, context="test item")


def test_phase_i_ids_ranges_and_canonical_ses():
    baseline, meta = prepare_dataset(*BASELINE_FILES)
    assert len(baseline) == 141
    validate_unique_ids(baseline, "id", context="Phase I")
    assert baseline[list(AI_EFA_ITEMS)].stack().between(1, 5).all()
    assert meta["ses_scored_cols"] == list(SES_INDEX_ITEMS)
    assert np.isclose(baseline["ses_index"].mean(), 0.0, atol=1e-12)

    duplicate = pd.DataFrame({"id": ["same", "same"]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_unique_ids(duplicate, "id", context="synthetic")


def test_2026_phase_i_schema_and_prior_course_groups():
    expected_pre = [row["pre_source_26"] for row in AI_ITEM_CODEBOOK]
    for path in BASELINE_26_FILES:
        columns = pd.read_csv(path, nrows=0).columns
        validate_item_order(columns, expected_pre, context=path.name)

    baseline, meta = prepare_dataset(*BASELINE_26_FILES)
    assert len(baseline) == 91
    assert meta["course_labels"] == ["1111", "1201"]
    assert meta["schema_versions"] == ["2026", "2026"]
    validate_unique_ids(baseline, "id", context="2026 Phase I")
    assert baseline[list(AI_EFA_ITEMS)].stack().between(1, 5).all()
    assert set(baseline["ai_course_taken_num"].dropna()) == {0, 1}

    descriptive, comparison = compare_ai_literacy_by_prior_course(baseline)
    assert descriptive.set_index("prior_ai_course")["n"].to_dict() == {
        "No": 60,
        "Yes": 31,
    }
    assert comparison["p_value_two_sided"].between(0, 1).all()

    no_prior_course = filter_prior_ai_course(baseline, keep=0)
    assert len(no_prior_course) == 60
    assert set(no_prior_course["ai_course_taken_num"].dropna()) == {0}
    assert no_prior_course["course"].astype(str).value_counts().to_dict() == {
        "1111": 49,
        "1201": 11,
    }
    with pytest.raises(ValueError, match="keep must be"):
        filter_prior_ai_course(baseline, keep=2)


def test_phase_ii_expected_matches_scoring_and_ses_preservation():
    baseline, followup, merged = university(years=(2025,))
    assert (len(baseline), len(followup), len(merged)) == (141, 49, 41)
    validate_unique_ids(merged, "id", context="Phase II")
    assert merged[[row["post_scored"] for row in AI_ITEM_CODEBOOK]].stack().between(1, 5).all()
    assert np.allclose(merged.ses_index, merged.id.map(baseline.set_index("id").ses_index))
    raw = pd.concat([pd.read_csv(path, dtype=str) for path in FOLLOWUP_FILES], ignore_index=True)
    for item in AI_ITEM_CODEBOOK:
        values = raw[item["post_source"]].str[0].astype(int)
        expected = 6 - values if item["post_position"] in REVERSE else values
        assert np.array_equal(followup[item["post_scored"]], expected)


def test_school_exports_and_complete_profiles():
    from .analysis import schools, PRIOR, SES
    from .functions_HS import HS_SES
    assert len(HS_SES) == 6 and "ses_school_type_ord" not in HS_SES
    results = schools()
    for label, counts in zip(["Invictus", "STTSS", "Combined"], [(16,15,7),(7,7,1),(23,22,8)]):
        d, g, tests, ranks, _ = results[label]
        assert (len(d), len(g), d[PRIOR].sum()) == counts
        assert (tests.n_lower + tests.n_higher == len(g)).all()
        assert (ranks.n == len(g)).all()
        assert len(tests) == len(ranks) == 14
        assert np.isclose(g[SES[1]].mean(), 0)
        assert np.allclose(g[SES[0]], g[HS_SES[:2]].mean(axis=1))
        assert np.allclose(d.ai_understanding, d.Understanding)
        assert np.allclose(d.ai_confidence, d.Confidence)
        assert tests.p_bh.between(0, 1).all()
    assert results["Combined"][4].iloc[0].higher_prior_course == 6
    assert np.isclose(results["Combined"][0].ai_lit_score.mean(), 794 / 230)


def test_hku_2026_linkage_keys_and_chart_order():
    from .analysis import AI, HKU
    pre, post, d = university(years=(2026,))
    assert (len(pre), len(post), len(d), post.id.eq("").sum()) == (91, 27, 20, 2)
    assert d.groupby("course").size().to_dict() == {"1111": 8, "1201": 12}
    assert d.id.is_unique and d.id.ne("").all()
    assert np.allclose(pre.set_index("id").loc[d.id, "SES"], d.SES)
    raw = pd.read_csv(HKU / "AI_Lit_Que_1111_II.csv")
    observed = post[post.course == "1111"][AI[5]+"_post"]
    assert np.array_equal(observed, 6 - raw["Q05_AI Conceptual 2"].str[0].astype(int))
    parts = [d[d.course == "1111"], d[d.course == "1201"], d]
    assert np.allclose([g[["Understanding", "Understanding post"]].mean() for g in parts],
                       [[3.05, 3.4], [43/12, 49/12], [3.37, 3.81]])
    assert np.allclose(d[["Understanding gain","Confidence gain","forward","without6"]].mean(),
                       [.44, .21, -.13, .20])


def test_hku_pooled_standardisation_and_matching():
    from .analysis import AI, FACT, SES, COHORTS, CONTROLS, DATA
    from reports_2026 import offerings, means
    a, b, d = university()
    assert [len(g) for g in offerings(a)] == [118, 23, 58, 33, 232]
    assert [len(g) for g in offerings(b)] == [39, 10, 13, 14, 76]
    assert [len(g) for g in offerings(d)] == [32, 9, 8, 12, 61]
    assert b.id.eq("").sum() == 7 and a.paired.sum() == 61
    assert a.id.is_unique and d.id.is_unique and d.id.ne("").all()
    keys = ["year", "course", "id"]
    assert set(map(tuple, d[keys].values)) == set(map(tuple, a[keys].values)) & set(map(tuple, b[keys].values))
    assert np.linalg.matrix_rank(a[CONTROLS]) == len(COHORTS)-1
    x = a[list(SES_INDEX_ITEMS)]
    pooled = ((x - x.mean()) / x.std(ddof=0)).mean(axis=1)
    assert np.allclose(a.SES, (pooled - pooled.mean()) / pooled.std(ddof=0))
    assert not np.isclose(a[a.year == 2025].SES.mean(), 0)
    cols = ["SES"] + FACT + SES
    assert np.allclose(d[cols], a.set_index("id").loc[d.id, cols])
    raw = pd.read_csv(DATA / "AI_Lit_follow_1111_25.csv")
    expected = 6 - raw["Q06_AI Conceptual 2"].astype(str).str[0].astype(int)
    assert np.array_equal(offerings(b)[0][AI[5]+"_post"], expected)
    assert np.allclose(means(d, ["Understanding gain","Confidence gain"])[:, -1],
                       [16.6/61, 6.6/61])
