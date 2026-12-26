"""Comprehensive statistical testing, assumption diagnostics, power analysis, and multiple-testing correction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.power import FTestAnovaPower, TTestIndPower
from statsmodels.stats.stattools import durbin_watson, jarque_bera
import statsmodels.api as sm


@dataclass
class StatisticalTestResult:
    """Structured output for every hypothesis test and diagnostic."""

    test_name: str
    null_hypothesis: str
    alternative_hypothesis: str
    assumptions: dict[str, dict[str, Any]]
    statistic_name: str
    statistic: float
    degrees_of_freedom: str | float | None
    p_value: float
    alpha: float
    reject_null: bool
    confidence_interval: tuple[float, float] | None = None
    ci_label: str = "95% CI"
    effect_size_name: str = ""
    effect_size: float | None = None
    effect_size_interpretation: str = ""
    interpretation: str = ""
    limitations: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _interpret_cohens_d(d: float) -> str:
    ad = abs(d)
    if ad < 0.2:
        return "Negligible"
    if ad < 0.5:
        return "Small"
    if ad < 0.8:
        return "Medium"
    return "Large"


def _interpret_r(r: float) -> str:
    ar = abs(r)
    if ar < 0.1:
        return "Negligible"
    if ar < 0.3:
        return "Weak"
    if ar < 0.5:
        return "Moderate"
    if ar < 0.7:
        return "Strong"
    return "Very strong"


def _interpret_eta_sq(eta2: float) -> str:
    if eta2 < 0.01:
        return "Negligible"
    if eta2 < 0.06:
        return "Small"
    if eta2 < 0.14:
        return "Medium"
    return "Large"


def _check_normality_series(s: pd.Series, label: str, alpha: float = 0.05) -> dict[str, Any]:
    clean = s.dropna().astype(float)
    n = len(clean)
    if n < 3:
        return {"passed": False, "detail": f"{label}: sample size n={n} too small for normality test."}
    if n <= 5000:
        stat, p = stats.shapiro(clean)
        method = "Shapiro-Wilk"
    else:
        stat, p = stats.normaltest(clean)
        method = "D'Agostino-Pearson"
    passed = bool(p >= alpha)
    return {
        "passed": passed,
        "detail": f"{label} ({method}, n={n}): stat={stat:.4f}, p={p:.4g} -> {'Normal' if passed else 'Non-normal'}",
    }


def recommend_statistical_tests(
    df: pd.DataFrame,
    col_a: str,
    col_b: str | None = None,
    paired: bool = False,
    alpha: float = 0.05,
) -> list[dict[str, str]]:
    """Recommend appropriate statistical tests based on column types, sample size, and assumptions."""
    recs: list[dict[str, str]] = []
    if col_a not in df.columns:
        return recs

    a_num = pd.api.types.is_numeric_dtype(df[col_a]) and not pd.api.types.is_bool_dtype(df[col_a])
    if col_b is None:
        if a_num:
            recs.append({"test": "Normality Test (Shapiro-Wilk / D'Agostino)", "reason": f"'{col_a}' is numeric; check distributional normality."})
            recs.append({"test": "One-Sample t-test", "reason": f"Compare mean of '{col_a}' against a reference benchmark."})
        else:
            recs.append({"test": "Frequency Table", "reason": f"'{col_a}' is categorical; inspect category proportions."})
        return recs

    if col_b not in df.columns:
        return recs

    b_num = pd.api.types.is_numeric_dtype(df[col_b]) and not pd.api.types.is_bool_dtype(df[col_b])

    if a_num and b_num:
        if paired:
            diff = (df[col_a] - df[col_b]).dropna()
            norm = _check_normality_series(diff, "Paired difference", alpha)
            if norm["passed"]:
                recs.append({"test": "Paired t-test", "reason": f"Both columns numeric, paired, and differences appear normal ({norm['detail']})."})
                recs.append({"test": "Wilcoxon Signed-Rank Test", "reason": "Nonparametric alternative to Paired t-test."})
            else:
                recs.append({"test": "Wilcoxon Signed-Rank Test", "reason": f"Paired differences deviate from normality ({norm['detail']})."})
                recs.append({"test": "Paired t-test", "reason": "Parametric option (robust for large n via CLT)."})
        else:
            na = _check_normality_series(df[col_a], col_a, alpha)
            nb = _check_normality_series(df[col_b], col_b, alpha)
            if na["passed"] and nb["passed"]:
                recs.append({"test": "Pearson Correlation", "reason": "Both numeric variables pass normality; measures linear association."})
                recs.append({"test": "Spearman Rank Correlation", "reason": "Monotonic alternative less sensitive to outliers."})
            else:
                recs.append({"test": "Spearman Rank Correlation", "reason": "At least one variable is non-normal; rank-based correlation is safer."})
                recs.append({"test": "Pearson Correlation", "reason": "Measures strictly linear association."})
    elif (a_num and not b_num) or (b_num and not a_num):
        num_col = col_a if a_num else col_b
        grp_col = col_b if a_num else col_a
        groups = [g[num_col].dropna().astype(float) for _, g in df.groupby(grp_col) if len(g[num_col].dropna()) >= 2]
        k = len(groups)
        if k == 2:
            n0 = _check_normality_series(groups[0], "Group 1", alpha)
            n1 = _check_normality_series(groups[1], "Group 2", alpha)
            if n0["passed"] and n1["passed"]:
                recs.append({"test": "Independent t-test (Welch/Student)", "reason": "2 groups, numeric outcome, both groups appear normal."})
                recs.append({"test": "Mann-Whitney U Test", "reason": "Nonparametric alternative."})
            else:
                recs.append({"test": "Mann-Whitney U Test", "reason": "2 groups with non-normal distributions or small/skewed samples."})
                recs.append({"test": "Independent t-test (Welch/Student)", "reason": "Parametric alternative (Welch handles unequal variances)."})
        elif k > 2:
            all_norm = all(_check_normality_series(g, f"Group {i+1}", alpha)["passed"] for i, g in enumerate(groups[:6]))
            if all_norm:
                recs.append({"test": "One-Way ANOVA", "reason": f"{k} groups with approximately normal distributions."})
                recs.append({"test": "Kruskal-Wallis H Test", "reason": "Nonparametric alternative."})
            else:
                recs.append({"test": "Kruskal-Wallis H Test", "reason": f"{k} groups where normality is violated."})
                recs.append({"test": "One-Way ANOVA", "reason": "Parametric alternative."})
    else:
        ct = pd.crosstab(df[col_a], df[col_b])
        if ct.shape == (2, 2):
            recs.append({"test": "Fisher's Exact Test", "reason": "2x2 contingency table; exact p-value valid for any sample size."})
            recs.append({"test": "Chi-Square Test of Independence", "reason": "Asymptotic test for 2x2 or larger tables."})
        else:
            recs.append({"test": "Chi-Square Test of Independence", "reason": "Two categorical variables; tests independence."})

    return recs


def run_normality_test(df: pd.DataFrame, column: str, alpha: float = 0.05) -> StatisticalTestResult:
    s = df[column].dropna().astype(float)
    n = len(s)
    if n < 3:
        raise ValueError("Need at least 3 non-null observations for normality testing.")
    if n <= 5000:
        stat, p = stats.shapiro(s)
        name = "Shapiro-Wilk Normality Test"
        stat_name = "W"
    else:
        stat, p = stats.normaltest(s)
        name = "D'Agostino-Pearson Omnibus Normality Test"
        stat_name = "K^2"
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name=name,
        null_hypothesis=f"'{column}' is drawn from a normal distribution.",
        alternative_hypothesis=f"'{column}' is not drawn from a normal distribution.",
        assumptions={"sample_size": {"passed": n >= 20, "detail": f"n = {n} observations"}},
        statistic_name=stat_name,
        statistic=float(stat),
        degrees_of_freedom=n,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        interpretation=(
            f"Reject H0 (p={p:.4g} < {alpha}): '{column}' significantly deviates from normality."
            if reject
            else f"Fail to reject H0 (p={p:.4g} >= {alpha}): no statistically significant evidence against normality."
        ),
        limitations=["Large samples (n > 1000) can detect trivial deviations from normality; inspect Q-Q plot or histogram."],
    )


def run_levene_test(df: pd.DataFrame, value_col: str, group_col: str, alpha: float = 0.05) -> StatisticalTestResult:
    groups = [g[value_col].dropna().astype(float).values for _, g in df.groupby(group_col) if len(g[value_col].dropna()) >= 2]
    if len(groups) < 2:
        raise ValueError("Need at least 2 groups with >= 2 observations each.")
    stat, p = stats.levene(*groups, center="median")
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="Levene's Test for Equality of Variances",
        null_hypothesis=f"All groups of '{group_col}' have equal variance in '{value_col}'.",
        alternative_hypothesis=f"At least one group of '{group_col}' has a different variance.",
        assumptions={"groups": {"passed": True, "detail": f"{len(groups)} groups tested (median-centered)"}},
        statistic_name="F",
        statistic=float(stat),
        degrees_of_freedom=f"({len(groups)-1}, {sum(len(g) for g in groups) - len(groups)})",
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        interpretation=(
            f"Reject H0 (p={p:.4g}): variances differ significantly across groups (prefer Welch's t-test or nonparametric tests)."
            if reject
            else f"Fail to reject H0 (p={p:.4g}): variance homogeneity assumption is tenable."
        ),
        limitations=["Uses median-centered Levene (Brown-Forsythe) for robustness against skewness."],
    )


def run_one_sample_t_test(df: pd.DataFrame, column: str, popmean: float, alpha: float = 0.05) -> StatisticalTestResult:
    s = df[column].dropna().astype(float)
    n = len(s)
    if n < 2:
        raise ValueError("Need at least 2 observations.")
    norm = _check_normality_series(s, column, alpha)
    stat, p = stats.ttest_1samp(s, popmean=popmean)
    mean, se = float(s.mean()), float(s.std(ddof=1) / np.sqrt(n))
    ci = stats.t.interval(1 - alpha, df=n - 1, loc=mean, scale=se) if se > 0 else (mean, mean)
    d = (mean - popmean) / float(s.std(ddof=1)) if s.std(ddof=1) > 0 else 0.0
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="One-Sample t-test",
        null_hypothesis=f"Mean of '{column}' equals {popmean}.",
        alternative_hypothesis=f"Mean of '{column}' does not equal {popmean}.",
        assumptions={"normality": norm},
        statistic_name="t",
        statistic=float(stat),
        degrees_of_freedom=n - 1,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        confidence_interval=(float(ci[0]), float(ci[1])),
        ci_label=f"{int((1-alpha)*100)}% CI for mean",
        effect_size_name="Cohen's d",
        effect_size=float(d),
        effect_size_interpretation=_interpret_cohens_d(d),
        interpretation=(
            f"Sample mean ({mean:.4f}) is significantly different from {popmean} (t={stat:.3f}, p={p:.4g})."
            if reject
            else f"No statistically significant difference between sample mean ({mean:.4f}) and {popmean} (p={p:.4g})."
        ),
        limitations=["Assumes independent observations and approximate normality (or n >= 30 via CLT)."],
    )


def run_independent_t_test(df: pd.DataFrame, value_col: str, group_col: str, alpha: float = 0.05) -> StatisticalTestResult:
    grouped = [(k, g[value_col].dropna().astype(float)) for k, g in df.groupby(group_col) if len(g[value_col].dropna()) >= 2]
    if len(grouped) != 2:
        raise ValueError(f"Independent t-test requires exactly 2 groups with >= 2 observations; found {len(grouped)}.")
    (name1, g1), (name2, g2) = grouped[0], grouped[1]
    n1, n2 = len(g1), len(g2)
    norm1 = _check_normality_series(g1, str(name1), alpha)
    norm2 = _check_normality_series(g2, str(name2), alpha)
    lev_stat, lev_p = stats.levene(g1, g2)
    equal_var = bool(lev_p >= alpha)

    stat, p = stats.ttest_ind(g1, g2, equal_var=equal_var)
    diff = float(g1.mean() - g2.mean())
    v1, v2 = float(g1.var(ddof=1)), float(g2.var(ddof=1))
    if equal_var:
        dof = float(n1 + n2 - 2)
        pooled_sd = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / dof)
        se = pooled_sd * np.sqrt(1 / n1 + 1 / n2)
        d = diff / pooled_sd if pooled_sd > 0 else 0.0
        test_label = "Independent Samples t-test (Student)"
    else:
        se = np.sqrt(v1 / n1 + v2 / n2)
        num = (v1 / n1 + v2 / n2) ** 2
        den = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
        dof = float(num / den) if den > 0 else float(n1 + n2 - 2)
        pooled_sd = np.sqrt((v1 + v2) / 2)
        d = diff / pooled_sd if pooled_sd > 0 else 0.0
        test_label = "Welch's Independent t-test (unequal variances)"

    ci = stats.t.interval(1 - alpha, df=dof, loc=diff, scale=se) if se > 0 else (diff, diff)
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name=test_label,
        null_hypothesis=f"Mean '{value_col}' is equal between '{name1}' and '{name2}'.",
        alternative_hypothesis=f"Mean '{value_col}' differs between '{name1}' and '{name2}'.",
        assumptions={
            "normality_group_1": norm1,
            "normality_group_2": norm2,
            "equal_variance_levene": {"passed": equal_var, "detail": f"Levene F={lev_stat:.3f}, p={lev_p:.4g}"},
        },
        statistic_name="t",
        statistic=float(stat),
        degrees_of_freedom=round(dof, 2),
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        confidence_interval=(float(ci[0]), float(ci[1])),
        ci_label=f"{int((1-alpha)*100)}% CI for mean difference ({name1} - {name2})",
        effect_size_name="Cohen's d",
        effect_size=float(d),
        effect_size_interpretation=_interpret_cohens_d(d),
        interpretation=(
            f"Significant difference between '{name1}' (mean={g1.mean():.3f}) and '{name2}' (mean={g2.mean():.3f}), p={p:.4g}, Cohen's d={d:.3f} ({_interpret_cohens_d(d)})."
            if reject
            else f"No statistically significant difference between '{name1}' and '{name2}' (p={p:.4g})."
        ),
        limitations=["Observational group differences do not establish causal effects without randomization or confounding control."],
    )


def run_paired_t_test(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> StatisticalTestResult:
    pair = df[[col_a, col_b]].dropna().astype(float)
    n = len(pair)
    if n < 2:
        raise ValueError("Need at least 2 complete pairs.")
    diff = pair[col_a] - pair[col_b]
    norm = _check_normality_series(diff, f"{col_a} - {col_b}", alpha)
    stat, p = stats.ttest_rel(pair[col_a], pair[col_b])
    mean_d, sd_d = float(diff.mean()), float(diff.std(ddof=1))
    se = sd_d / np.sqrt(n)
    ci = stats.t.interval(1 - alpha, df=n - 1, loc=mean_d, scale=se) if se > 0 else (mean_d, mean_d)
    dz = mean_d / sd_d if sd_d > 0 else 0.0
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="Paired Samples t-test",
        null_hypothesis=f"Mean paired difference ({col_a} - {col_b}) equals 0.",
        alternative_hypothesis=f"Mean paired difference ({col_a} - {col_b}) does not equal 0.",
        assumptions={"normality_of_differences": norm},
        statistic_name="t",
        statistic=float(stat),
        degrees_of_freedom=n - 1,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        confidence_interval=(float(ci[0]), float(ci[1])),
        ci_label=f"{int((1-alpha)*100)}% CI for paired difference",
        effect_size_name="Cohen's dz",
        effect_size=float(dz),
        effect_size_interpretation=_interpret_cohens_d(dz),
        interpretation=(
            f"Significant paired difference (mean diff={mean_d:.4f}, t={stat:.3f}, p={p:.4g})."
            if reject
            else f"No significant paired difference (mean diff={mean_d:.4f}, p={p:.4g})."
        ),
        limitations=["Assumes paired differences are independent and approximately normal."],
    )


def run_mann_whitney(df: pd.DataFrame, value_col: str, group_col: str, alpha: float = 0.05) -> StatisticalTestResult:
    grouped = [(k, g[value_col].dropna().astype(float)) for k, g in df.groupby(group_col) if len(g[value_col].dropna()) >= 1]
    if len(grouped) != 2:
        raise ValueError("Mann-Whitney U test requires exactly 2 groups.")
    (name1, g1), (name2, g2) = grouped[0], grouped[1]
    stat, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    n1, n2 = len(g1), len(g2)
    r_rb = 1.0 - (2.0 * stat) / (n1 * n2)
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="Mann-Whitney U Test",
        null_hypothesis=f"Distributions of '{value_col}' are identical across '{name1}' and '{name2}'.",
        alternative_hypothesis=f"Distributions of '{value_col}' differ between '{name1}' and '{name2}'.",
        assumptions={"independence": {"passed": True, "detail": f"n1={n1}, n2={n2}; no normality required"}},
        statistic_name="U",
        statistic=float(stat),
        degrees_of_freedom=None,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        effect_size_name="Rank-biserial r",
        effect_size=float(r_rb),
        effect_size_interpretation=_interpret_r(r_rb),
        interpretation=(
            f"Significant distributional shift between '{name1}' (median={g1.median():.3f}) and '{name2}' (median={g2.median():.3f}), U={stat:.1f}, p={p:.4g}."
            if reject
            else f"No significant distributional difference between '{name1}' and '{name2}' (p={p:.4g})."
        ),
        limitations=["Tests stochastic dominance/distribution shift; only tests medians specifically if shapes are similar."],
    )


def run_wilcoxon(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> StatisticalTestResult:
    pair = df[[col_a, col_b]].dropna().astype(float)
    if len(pair) < 2:
        raise ValueError("Need at least 2 complete pairs.")
    stat, p = stats.wilcoxon(pair[col_a], pair[col_b])
    n = len(pair)
    z_approx = stats.norm.isf(p / 2.0) if p > 0 else 0.0
    r_eff = z_approx / np.sqrt(n)
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="Wilcoxon Signed-Rank Test",
        null_hypothesis=f"Median difference between '{col_a}' and '{col_b}' is zero.",
        alternative_hypothesis=f"Median difference between '{col_a}' and '{col_b}' is non-zero.",
        assumptions={"symmetry": {"passed": True, "detail": f"{n} pairs; nonparametric (no normality required)"}},
        statistic_name="W",
        statistic=float(stat),
        degrees_of_freedom=None,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        effect_size_name="Matched-pairs r",
        effect_size=float(r_eff),
        effect_size_interpretation=_interpret_r(r_eff),
        interpretation=(
            f"Significant paired shift between '{col_a}' and '{col_b}' (W={stat:.1f}, p={p:.4g})."
            if reject
            else f"No significant paired shift between '{col_a}' and '{col_b}' (p={p:.4g})."
        ),
        limitations=["Assumes paired differences are symmetrically distributed around the median."],
    )


def run_one_way_anova(df: pd.DataFrame, value_col: str, group_col: str, alpha: float = 0.05) -> StatisticalTestResult:
    grouped = [(k, g[value_col].dropna().astype(float)) for k, g in df.groupby(group_col) if len(g[value_col].dropna()) >= 2]
    if len(grouped) < 2:
        raise ValueError("One-Way ANOVA requires at least 2 groups with >= 2 observations.")
    arrays = [g.values for _, g in grouped]
    stat, p = stats.f_oneway(*arrays)
    lev_stat, lev_p = stats.levene(*arrays)
    k = len(arrays)
    n_total = sum(len(a) for a in arrays)
    grand_mean = np.mean(np.concatenate(arrays))
    ss_between = sum(len(a) * (np.mean(a) - grand_mean) ** 2 for a in arrays)
    ss_total = sum(np.sum((a - grand_mean) ** 2) for a in arrays)
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="One-Way ANOVA",
        null_hypothesis=f"All {k} groups of '{group_col}' have equal mean '{value_col}'.",
        alternative_hypothesis=f"At least one group mean differs.",
        assumptions={
            "equal_variance_levene": {"passed": bool(lev_p >= alpha), "detail": f"Levene F={lev_stat:.3f}, p={lev_p:.4g}"}
        },
        statistic_name="F",
        statistic=float(stat),
        degrees_of_freedom=f"({k - 1}, {n_total - k})",
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        effect_size_name="Eta-squared (η²)",
        effect_size=eta_sq,
        effect_size_interpretation=_interpret_eta_sq(eta_sq),
        interpretation=(
            f"Significant group effect across '{group_col}' (F={stat:.3f}, p={p:.4g}, η²={eta_sq:.3f} [{_interpret_eta_sq(eta_sq)}])."
            if reject
            else f"No significant difference across '{group_col}' groups (F={stat:.3f}, p={p:.4g})."
        ),
        limitations=["Omnibus test only; does not identify which specific pair(s) differ without post-hoc tests."],
    )


def run_kruskal_wallis(df: pd.DataFrame, value_col: str, group_col: str, alpha: float = 0.05) -> StatisticalTestResult:
    grouped = [g[value_col].dropna().astype(float).values for _, g in df.groupby(group_col) if len(g[value_col].dropna()) >= 1]
    if len(grouped) < 2:
        raise ValueError("Kruskal-Wallis requires at least 2 groups.")
    stat, p = stats.kruskal(*grouped)
    k = len(grouped)
    n_total = sum(len(g) for g in grouped)
    eps_sq = float((stat - k + 1) / (n_total - k)) if n_total > k else 0.0
    eps_sq = max(0.0, eps_sq)
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="Kruskal-Wallis H Test",
        null_hypothesis=f"All {k} groups of '{group_col}' come from the same distribution.",
        alternative_hypothesis="At least one group stochastically dominates another.",
        assumptions={"nonparametric": {"passed": True, "detail": f"{k} groups, n={n_total}; no normality required"}},
        statistic_name="H",
        statistic=float(stat),
        degrees_of_freedom=k - 1,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        effect_size_name="Epsilon-squared (ε²)",
        effect_size=eps_sq,
        effect_size_interpretation=_interpret_eta_sq(eps_sq),
        interpretation=(
            f"Significant difference across '{group_col}' distributions (H={stat:.3f}, p={p:.4g})."
            if reject
            else f"No significant difference across '{group_col}' distributions (p={p:.4g})."
        ),
        limitations=["Omnibus rank test; follow up with pairwise Mann-Whitney + multiple-testing correction if significant."],
    )


def run_manova(df: pd.DataFrame, dep_cols: list[str], group_col: str, alpha: float = 0.05) -> StatisticalTestResult:
    if len(dep_cols) < 2:
        raise ValueError("MANOVA requires at least 2 numeric dependent variables.")
    sub = df[dep_cols + [group_col]].dropna()
    if len(sub) < len(dep_cols) + 5:
        raise ValueError("Insufficient complete rows for MANOVA.")
    # Quote column names safely via Q() for Patsy formula
    lhs = " + ".join(f"Q('{c}')" for c in dep_cols)
    formula = f"{lhs} ~ C(Q('{group_col}'))"
    mv = MANOVA.from_formula(formula, data=sub)
    res_table = mv.mv_test().results[f"C(Q('{group_col}'))"]["stat"]
    pillai = res_table.loc["Pillai's trace"]
    stat_val = float(pillai["Value"])
    f_val = float(pillai["F Value"])
    p_val = float(pillai["Pr > F"])
    reject = bool(p_val < alpha)
    return StatisticalTestResult(
        test_name="One-Way MANOVA (Pillai's Trace)",
        null_hypothesis=f"Multivariate mean vector of {dep_cols} is equal across '{group_col}' groups.",
        alternative_hypothesis="Multivariate mean vector differs for at least one group.",
        assumptions={"sample_size": {"passed": len(sub) >= 30, "detail": f"n={len(sub)} complete observations"}},
        statistic_name="Pillai's Trace (F)",
        statistic=f_val,
        degrees_of_freedom=f"({pillai['Num DF']}, {pillai['Den DF']})",
        p_value=p_val,
        alpha=alpha,
        reject_null=reject,
        effect_size_name="Pillai's Trace",
        effect_size=stat_val,
        effect_size_interpretation=_interpret_eta_sq(stat_val),
        interpretation=(
            f"Significant multivariate group effect (Pillai={stat_val:.3f}, F={f_val:.3f}, p={p_val:.4g})."
            if reject
            else f"No significant multivariate group effect (p={p_val:.4g})."
        ),
        limitations=["Assumes multivariate normality and homogeneity of covariance matrices."],
    )


def run_chi_square(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> StatisticalTestResult:
    ct = pd.crosstab(df[col_a], df[col_b])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError("Chi-square requires at least 2 categories in each variable.")
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n = ct.values.sum()
    min_dim = min(ct.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if (n * min_dim) > 0 else 0.0
    low_expected = int((expected < 5).sum())
    pct_low = low_expected / expected.size * 100.0
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="Chi-Square Test of Independence",
        null_hypothesis=f"'{col_a}' and '{col_b}' are independent.",
        alternative_hypothesis=f"'{col_a}' and '{col_b}' are associated (not independent).",
        assumptions={
            "expected_frequencies": {
                "passed": pct_low <= 20.0,
                "detail": f"{low_expected}/{expected.size} cells have expected count < 5 ({pct_low:.1f}%)",
            }
        },
        statistic_name="χ²",
        statistic=float(chi2),
        degrees_of_freedom=int(dof),
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        effect_size_name="Cramér's V",
        effect_size=cramers_v,
        effect_size_interpretation=_interpret_r(cramers_v),
        interpretation=(
            f"Significant association between '{col_a}' and '{col_b}' (χ²={chi2:.3f}, p={p:.4g}, Cramér's V={cramers_v:.3f})."
            if reject
            else f"No statistically significant association between '{col_a}' and '{col_b}' (p={p:.4g})."
        ),
        limitations=["Association does not imply causation. If >20% of cells have expected count < 5, prefer Fisher's Exact test."],
    )


def run_fisher_exact(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> StatisticalTestResult:
    ct = pd.crosstab(df[col_a], df[col_b])
    if ct.shape != (2, 2):
        raise ValueError(f"Fisher's Exact Test requires a 2x2 table; got {ct.shape}.")
    odds_ratio, p = stats.fisher_exact(ct.values)
    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name="Fisher's Exact Test",
        null_hypothesis=f"'{col_a}' and '{col_b}' are independent (Odds Ratio = 1).",
        alternative_hypothesis=f"'{col_a}' and '{col_b}' are associated (Odds Ratio != 1).",
        assumptions={"exact_test": {"passed": True, "detail": "2x2 exact hypergeometric test; valid for small counts"}},
        statistic_name="Odds Ratio",
        statistic=float(odds_ratio),
        degrees_of_freedom=None,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        effect_size_name="Odds Ratio",
        effect_size=float(odds_ratio),
        effect_size_interpretation="OR > 1 positive association; OR < 1 negative association",
        interpretation=(
            f"Significant association (OR={odds_ratio:.3f}, exact p={p:.4g})."
            if reject
            else f"No significant association (OR={odds_ratio:.3f}, exact p={p:.4g})."
        ),
        limitations=["Applicable to 2x2 contingency tables only."],
    )


def run_correlation_test(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    method: Literal["pearson", "spearman"] = "pearson",
    alpha: float = 0.05,
) -> StatisticalTestResult:
    pair = df[[col_a, col_b]].dropna().astype(float)
    n = len(pair)
    if n < 3:
        raise ValueError("Need at least 3 complete pairs for correlation.")
    if method == "pearson":
        r, p = stats.pearsonr(pair[col_a], pair[col_b])
        name = "Pearson Correlation Test"
        assumptions = {
            "normality_a": _check_normality_series(pair[col_a], col_a, alpha),
            "normality_b": _check_normality_series(pair[col_b], col_b, alpha),
        }
    else:
        r, p = stats.spearmanr(pair[col_a], pair[col_b])
        name = "Spearman Rank Correlation Test"
        assumptions = {"monotonicity": {"passed": True, "detail": f"n={n}; rank-based, no normality required"}}

    # Fisher z confidence interval
    ci = None
    if n > 3 and abs(r) < 0.999999:
        z = np.arctanh(r)
        se = 1.0 / np.sqrt(n - 3)
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ci = (float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se)))

    reject = bool(p < alpha)
    return StatisticalTestResult(
        test_name=name,
        null_hypothesis=f"Population correlation between '{col_a}' and '{col_b}' is 0.",
        alternative_hypothesis=f"Population correlation between '{col_a}' and '{col_b}' is non-zero.",
        assumptions=assumptions,
        statistic_name="r" if method == "pearson" else "rho",
        statistic=float(r),
        degrees_of_freedom=n - 2,
        p_value=float(p),
        alpha=alpha,
        reject_null=reject,
        confidence_interval=ci,
        ci_label=f"{int((1-alpha)*100)}% CI for correlation",
        effect_size_name="R² (Variance Explained)",
        effect_size=float(r ** 2),
        effect_size_interpretation=_interpret_r(r),
        interpretation=(
            f"Statistically significant {_interpret_r(r).lower()} correlation (r={r:.3f}, R²={r**2:.3f}, p={p:.4g}). Note: correlation does NOT imply causation."
            if reject
            else f"No statistically significant correlation (r={r:.3f}, p={p:.4g})."
        ),
        limitations=["Correlation measures association only and never proves causation; confounders or non-linear relationships may exist."],
    )


def run_ols_diagnostics(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Fit OLS regression with Statsmodels and return summary + residual & VIF diagnostics."""
    cols = [target_col] + [c for c in feature_cols if c != target_col]
    sub = df[cols].dropna().astype(float)
    if len(sub) < len(feature_cols) + 5:
        raise ValueError("Insufficient complete numeric rows for OLS diagnostics.")

    y = sub[target_col]
    X = sm.add_constant(sub[feature_cols], has_constant="add")
    model = sm.OLS(y, X).fit()

    resid = model.resid
    dw = float(durbin_watson(resid))
    jb_stat, jb_p, _, _ = jarque_bera(resid)
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, X)

    vifs = {}
    if len(feature_cols) >= 2:
        X_no_const = sub[feature_cols].values
        for i, feat in enumerate(feature_cols):
            try:
                vifs[feat] = round(float(variance_inflation_factor(X_no_const, i)), 3)
            except Exception:
                vifs[feat] = float("nan")

    coef_table = pd.DataFrame(
        {
            "Feature": model.params.index,
            "Coef": model.params.values,
            "Std Err": model.bse.values,
            "t": model.tvalues.values,
            "p_value": model.pvalues.values,
            "CI_Low": model.conf_int(alpha=alpha)[0].values,
            "CI_High": model.conf_int(alpha=alpha)[1].values,
        }
    )

    return {
        "n": int(model.nobs),
        "r2": float(model.rsquared),
        "adj_r2": float(model.rsquared_adj),
        "f_stat": float(model.fvalue) if model.fvalue is not None else np.nan,
        "f_pvalue": float(model.f_pvalue) if model.f_pvalue is not None else np.nan,
        "aic": float(model.aic),
        "bic": float(model.bic),
        "durbin_watson": dw,
        "jarque_bera_p": float(jb_p),
        "breusch_pagan_p": float(bp_p),
        "vifs": vifs,
        "coefficients": coef_table,
    }


def compute_power_analysis(
    test_type: Literal["two_sample_t", "one_way_anova"],
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.80,
    n_groups: int = 3,
) -> dict[str, Any]:
    """Compute required sample size per group for target statistical power."""
    if effect_size <= 0:
        raise ValueError("Effect size must be positive.")
    if test_type == "two_sample_t":
        n_per_group = TTestIndPower().solve_power(effect_size=effect_size, alpha=alpha, power=power, alternative="two-sided")
        return {
            "test_type": "Two-Sample Independent t-test",
            "effect_size": effect_size,
            "alpha": alpha,
            "target_power": power,
            "required_n_per_group": int(np.ceil(n_per_group)),
            "total_n": int(np.ceil(n_per_group)) * 2,
        }
    n_total = FTestAnovaPower().solve_power(effect_size=effect_size, alpha=alpha, power=power, k_groups=n_groups)
    return {
        "test_type": f"One-Way ANOVA ({n_groups} groups)",
        "effect_size_f": effect_size,
        "alpha": alpha,
        "target_power": power,
        "required_n_per_group": int(np.ceil(n_total / n_groups)),
        "total_n": int(np.ceil(n_total)),
    }


def apply_multiple_testing_correction(
    p_values: list[float],
    labels: list[str] | None = None,
    method: Literal["fdr_bh", "bonferroni", "holm"] = "fdr_bh",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Adjust p-values for multiple comparisons."""
    if not p_values:
        return pd.DataFrame()
    reject, p_adj, _, _ = multipletests(p_values, alpha=alpha, method=method)
    return pd.DataFrame(
        {
            "Test": labels or [f"Test {i+1}" for i in range(len(p_values))],
            "Raw p-value": p_values,
            "Adjusted p-value": np.round(p_adj, 6),
            "Method": method,
            f"Significant (alpha={alpha})": reject,
        }
    )
