"""Tests for EDA and statistical correctness validated against SciPy/Statsmodels."""

import numpy as np
import pandas as pd
from scipy import stats

from datamind.eda.analyzer import descriptive_statistics, groupby_analysis
from datamind.statistics.engine import (
    apply_multiple_testing_correction,
    compute_power_analysis,
    recommend_statistical_tests,
    run_chi_square,
    run_correlation_test,
    run_fisher_exact,
    run_independent_t_test,
    run_kruskal_wallis,
    run_mann_whitney,
    run_manova,
    run_ols_diagnostics,
    run_one_sample_t_test,
    run_one_way_anova,
    run_paired_t_test,
    run_wilcoxon,
)


def test_statistical_tests_match_scipy_reference():
    rng = np.random.default_rng(42)
    g1 = rng.normal(10.0, 2.0, size=40)
    g2 = rng.normal(12.5, 2.0, size=40)
    df = pd.DataFrame(
        {
            "value": np.concatenate([g1, g2]),
            "group": ["A"] * 40 + ["B"] * 40,
            "x": rng.normal(0, 1, size=80),
        }
    )
    df["y"] = 2.0 * df["x"] + rng.normal(0, 0.5, size=80)

    # Independent t-test
    res_t = run_independent_t_test(df, "value", "group")
    ref_t, ref_p = stats.ttest_ind(g1, g2, equal_var=(res_t.assumptions["equal_variance_levene"]["passed"]))
    assert np.isclose(res_t.statistic, ref_t, atol=1e-6)
    assert np.isclose(res_t.p_value, ref_p, atol=1e-6)
    assert res_t.reject_null is True

    # Mann-Whitney
    res_mw = run_mann_whitney(df, "value", "group")
    ref_u, ref_mwp = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    assert np.isclose(res_mw.statistic, ref_u, atol=1e-6)
    assert np.isclose(res_mw.p_value, ref_mwp, atol=1e-6)

    # One-sample t-test
    res_1s = run_one_sample_t_test(df.iloc[:40], "value", popmean=10.0)
    assert res_1s.p_value > 0.05

    # Paired t & Wilcoxon
    df_pair = pd.DataFrame({"pre": g1, "post": g1 + 1.5})
    res_pt = run_paired_t_test(df_pair, "pre", "post")
    assert res_pt.reject_null is True
    res_wx = run_wilcoxon(df_pair, "pre", "post")
    assert res_wx.reject_null is True

    # Correlation
    res_corr = run_correlation_test(df, "x", "y", method="pearson")
    assert res_corr.statistic > 0.85
    assert "does NOT imply causation" in res_corr.interpretation

    # ANOVA & Kruskal-Wallis
    df_3 = pd.DataFrame({"val": np.concatenate([g1, g2, g1 + 5]), "grp": ["A"] * 40 + ["B"] * 40 + ["C"] * 40})
    assert run_one_way_anova(df_3, "val", "grp").reject_null is True
    assert run_kruskal_wallis(df_3, "val", "grp").reject_null is True

    # MANOVA
    df_3["val2"] = df_3["val"] * 0.5 + rng.normal(0, 0.5, size=120)
    assert run_manova(df_3, ["val", "val2"], "grp").reject_null is True

    # Chi-Square & Fisher
    df_cat = pd.DataFrame({"a": ["X"] * 20 + ["Y"] * 20, "b": ["Yes"] * 18 + ["No"] * 2 + ["Yes"] * 3 + ["No"] * 17})
    assert run_chi_square(df_cat, "a", "b").reject_null is True
    assert run_fisher_exact(df_cat, "a", "b").reject_null is True

    # OLS & VIF
    ols = run_ols_diagnostics(df, "y", ["x"])
    assert ols["r2"] > 0.8

    # Recommender, Power, Multiple testing
    recs = recommend_statistical_tests(df, "value", "group")
    assert len(recs) >= 1
    pwr = compute_power_analysis("two_sample_t", effect_size=0.5, power=0.80)
    assert pwr["required_n_per_group"] == 64
    fdr = apply_multiple_testing_correction([0.001, 0.04, 0.50], method="fdr_bh")
    assert len(fdr) == 3

    # EDA
    assert not descriptive_statistics(df).empty
    assert len(groupby_analysis(df, ["group"], "value")) == 2
