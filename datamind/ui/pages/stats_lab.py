"""Statistical Testing Lab with Smart Test Recommender, Assumptions, Effect Sizes, Power, and FDR."""

from __future__ import annotations

import streamlit as st

from datamind.statistics.engine import (
    StatisticalTestResult,
    apply_multiple_testing_correction,
    compute_power_analysis,
    recommend_statistical_tests,
    run_chi_square,
    run_correlation_test,
    run_fisher_exact,
    run_independent_t_test,
    run_kruskal_wallis,
    run_levene_test,
    run_mann_whitney,
    run_manova,
    run_normality_test,
    run_ols_diagnostics,
    run_one_sample_t_test,
    run_one_way_anova,
    run_paired_t_test,
    run_wilcoxon,
)
from datamind.ui.state import add_stat_result, get_workspace


def _render_result(res: StatisticalTestResult) -> None:
    st.success(f"**{res.test_name}** — {'Reject H0' if res.reject_null else 'Fail to reject H0'} (alpha = {res.alpha})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(res.statistic_name, f"{res.statistic:.4f}")
    m2.metric("p-value", f"{res.p_value:.4g}")
    m3.metric("Degrees of Freedom", str(res.degrees_of_freedom) if res.degrees_of_freedom is not None else "N/A")
    m4.metric(res.effect_size_name or "Effect Size", f"{res.effect_size:.4f}" if res.effect_size is not None else "N/A")

    st.write(f"**Null Hypothesis (H0):** {res.null_hypothesis}")
    st.write(f"**Alternative Hypothesis (H1):** {res.alternative_hypothesis}")
    if res.confidence_interval is not None:
        st.write(f"**{res.ci_label}:** [{res.confidence_interval[0]:.4f}, {res.confidence_interval[1]:.4f}]")
    if res.effect_size_interpretation:
        st.write(f"**Effect Size Interpretation:** {res.effect_size_interpretation}")
    st.info(f"**Interpretation:** {res.interpretation}")

    with st.expander("Assumption Checks & Limitations"):
        for k, v in res.assumptions.items():
            badge = "PASS" if v.get("passed") else "CHECK"
            st.write(f"- **[{badge}] {k}:** {v.get('detail')}")
        for lim in res.limitations:
            st.caption(f"Limitation: {lim}")


def render() -> None:
    st.title("Statistical Testing Lab")
    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        st.warning("Load a dataset in Upload & Workspace first.")
        return

    df = entry.working_df
    num_cols = df.select_dtypes(include="number").columns.tolist()
    all_cols = df.columns.tolist()

    t_rec, t_run, t_ols, t_power = st.tabs(
        ["Smart Test Recommender", "Run Hypothesis Test", "OLS Regression Diagnostics", "Power & Multiple Testing"]
    )

    with t_rec:
        st.write("Select 1 or 2 variables to automatically inspect normality/variance and recommend valid tests.")
        c1, c2, c3 = st.columns(3)
        col_a = c1.selectbox("Variable A", all_cols, key="rec_a")
        col_b = c2.selectbox("Variable B (optional)", ["None"] + all_cols, key="rec_b")
        paired = c3.checkbox("Paired / Repeated Measures?", value=False)
        if st.button("Recommend Tests", type="primary"):
            recs = recommend_statistical_tests(df, col_a, None if col_b == "None" else col_b, paired=paired)
            for r in recs:
                st.markdown(f"- **{r['test']}**: {r['reason']}")

    with t_run:
        alpha = st.slider("Significance Level (alpha)", 0.01, 0.10, 0.05, 0.01)
        test_choice = st.selectbox(
            "Select Statistical Test",
            [
                "Independent t-test (Student/Welch)",
                "Mann-Whitney U Test",
                "One-Way ANOVA",
                "Kruskal-Wallis H Test",
                "Paired t-test",
                "Wilcoxon Signed-Rank Test",
                "One-Sample t-test",
                "Pearson Correlation",
                "Spearman Correlation",
                "Chi-Square Test of Independence",
                "Fisher's Exact Test (2x2)",
                "Normality Test (Shapiro-Wilk)",
                "Levene's Variance Test",
                "One-Way MANOVA",
            ],
        )

        res: StatisticalTestResult | None = None
        try:
            if test_choice in {"Independent t-test (Student/Welch)", "Mann-Whitney U Test", "One-Way ANOVA", "Kruskal-Wallis H Test", "Levene's Variance Test"}:
                v_col = st.selectbox("Numeric Outcome", num_cols, key="st_val")
                g_col = st.selectbox("Grouping Variable", [c for c in all_cols if c != v_col], key="st_grp")
                if st.button("Run Test", type="primary"):
                    fn = {
                        "Independent t-test (Student/Welch)": run_independent_t_test,
                        "Mann-Whitney U Test": run_mann_whitney,
                        "One-Way ANOVA": run_one_way_anova,
                        "Kruskal-Wallis H Test": run_kruskal_wallis,
                        "Levene's Variance Test": run_levene_test,
                    }[test_choice]
                    res = fn(df, v_col, g_col, alpha=alpha)

            elif test_choice in {"Paired t-test", "Wilcoxon Signed-Rank Test", "Pearson Correlation", "Spearman Correlation"}:
                c1 = st.selectbox("Variable 1", num_cols, key="st_c1")
                c2 = st.selectbox("Variable 2", [c for c in num_cols if c != c1] or num_cols, key="st_c2")
                if st.button("Run Test", type="primary"):
                    if test_choice == "Paired t-test":
                        res = run_paired_t_test(df, c1, c2, alpha=alpha)
                    elif test_choice == "Wilcoxon Signed-Rank Test":
                        res = run_wilcoxon(df, c1, c2, alpha=alpha)
                    elif test_choice == "Pearson Correlation":
                        res = run_correlation_test(df, c1, c2, method="pearson", alpha=alpha)
                    else:
                        res = run_correlation_test(df, c1, c2, method="spearman", alpha=alpha)

            elif test_choice == "One-Sample t-test":
                c1 = st.selectbox("Numeric Variable", num_cols, key="st_1s")
                popmean = st.number_input("Benchmark Population Mean (H0)", value=0.0)
                if st.button("Run Test", type="primary"):
                    res = run_one_sample_t_test(df, c1, popmean=popmean, alpha=alpha)

            elif test_choice == "Normality Test (Shapiro-Wilk)":
                c1 = st.selectbox("Numeric Variable", num_cols, key="st_norm")
                if st.button("Run Test", type="primary"):
                    res = run_normality_test(df, c1, alpha=alpha)

            elif test_choice in {"Chi-Square Test of Independence", "Fisher's Exact Test (2x2)"}:
                c1 = st.selectbox("Categorical Variable 1", all_cols, key="st_chi1")
                c2 = st.selectbox("Categorical Variable 2", [c for c in all_cols if c != c1], key="st_chi2")
                if st.button("Run Test", type="primary"):
                    res = run_chi_square(df, c1, c2, alpha=alpha) if "Chi-Square" in test_choice else run_fisher_exact(df, c1, c2, alpha=alpha)

            elif test_choice == "One-Way MANOVA":
                deps = st.multiselect("Dependent Numeric Variables (2+)", num_cols)
                grp = st.selectbox("Grouping Variable", [c for c in all_cols if c not in deps])
                if st.button("Run MANOVA", type="primary") and len(deps) >= 2:
                    res = run_manova(df, deps, grp, alpha=alpha)

            if res is not None:
                add_stat_result(res)
                _render_result(res)
        except Exception as exc:
            st.error(f"Test could not be executed: {exc}")

    with t_ols:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns for OLS diagnostics.")
        else:
            tgt = st.selectbox("Target (Y)", num_cols, key="ols_y")
            feats = st.multiselect("Predictors (X)", [c for c in num_cols if c != tgt])
            if st.button("Run OLS Diagnostics", type="primary") and feats:
                try:
                    diag = run_ols_diagnostics(df, tgt, feats)
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("R²", f"{diag['r2']:.4f}")
                    m2.metric("Adjusted R²", f"{diag['adj_r2']:.4f}")
                    m3.metric("Durbin-Watson", f"{diag['durbin_watson']:.3f}")
                    m4.metric("Breusch-Pagan p", f"{diag['breusch_pagan_p']:.4g}")
                    st.dataframe(diag["coefficients"], use_container_width=True)
                    if diag["vifs"]:
                        st.write("**Variance Inflation Factors (VIF > 5 indicates multicollinearity):**", diag["vifs"])
                except Exception as exc:
                    st.error(f"OLS error: {exc}")

    with t_power:
        pc1, pc2 = st.columns(2)
        with pc1:
            st.subheader("Sample Size & Power Analysis")
            pt = st.selectbox("Test Type", ["two_sample_t", "one_way_anova"])
            eff = st.number_input("Target Effect Size (Cohen's d or f)", min_value=0.05, max_value=3.0, value=0.5, step=0.05)
            pwr = st.slider("Desired Power (1 - beta)", 0.50, 0.99, 0.80, 0.05)
            ng = st.number_input("Groups (ANOVA)", min_value=2, max_value=20, value=3)
            if st.button("Calculate Required N"):
                st.json(compute_power_analysis(pt, eff, power=pwr, n_groups=int(ng)))
        with pc2:
            st.subheader("Multiple-Testing Correction")
            raw_p_str = st.text_input("Comma-separated p-values", value="0.01, 0.04, 0.03, 0.25")
            corr_m = st.selectbox("Method", ["fdr_bh", "bonferroni", "holm"])
            if st.button("Adjust p-values"):
                try:
                    pvals = [float(x.strip()) for x in raw_p_str.split(",") if x.strip()]
                    st.dataframe(apply_multiple_testing_correction(pvals, method=corr_m), use_container_width=True)
                except Exception as exc:
                    st.error(f"Invalid p-values: {exc}")
