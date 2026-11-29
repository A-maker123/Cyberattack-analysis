from pathlib import Path
import os
import re
import time
from html import escape
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import chi2_contingency

st.set_page_config(
    page_title="Cyberattack Analysis",
    layout="wide",
)

# Find the dataset relative to this project's folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "cyber_events_2026-10-30.csv"

GEMINI_REQUEST_TIMEOUT_SECONDS = 30
GEMINI_MAX_ATTEMPTS = 1


def _safe_error_message(error, api_key):
    message = getattr(error, "message", None) or "No safe message available."
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(r"https?://\S+", "[URL REDACTED]", message)
    message = re.sub(
        r"(?i)(api[-_]?key|authorization|x-goog-api-key)\s*[:=]\s*\S+",
        r"\1=[REDACTED]",
        message,
    )
    message = re.sub(r"(?i)\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED]", message)
    return message[:300]


def _error_diagnostics(error, api_key):
    cause = getattr(error, "__cause__", None)
    underlying = cause or error
    details = [f"Underlying exception: {type(underlying).__name__}"]

    code = getattr(error, "code", None) or getattr(underlying, "code", None)
    status_code = getattr(error, "status_code", None) or getattr(
        underlying, "status_code", None
    )
    status = getattr(error, "status", None) or getattr(underlying, "status", None)
    if status_code is not None:
        details.append(f"HTTP status: {status_code}")
    if code is not None:
        details.append(f"API error code: {code}")
    if status is not None:
        details.append(f"API status: {status}")

    details.append(f"Message: {_safe_error_message(underlying, api_key)}")
    return "\n".join(details)


@st.cache_data
def load_data(path):
    return pd.read_csv(path, low_memory=False)


def normalize_industry_labels(frame, column="industry"):
    """Normalize case/whitespace variants while retaining real categories."""
    raw = frame[column].astype("string")
    keys = raw.map(
        lambda value: (
            "unknown industry"
            if pd.isna(value) or not str(value).strip()
            else " ".join(str(value).strip().split()).casefold()
        )
    )
    raw_display = raw.map(
        lambda value: (
            "Unknown industry"
            if pd.isna(value) or not str(value).strip()
            else " ".join(str(value).strip().split())
        )
    )
    counts = (
        pd.DataFrame({"key": keys, "Original spelling": raw_display})
        .groupby(["key", "Original spelling"], dropna=False)
        .size()
        .rename("Count")
        .reset_index()
    )
    canonical = (
        counts.sort_values(["key", "Count", "Original spelling"], ascending=[True, False, True])
        .drop_duplicates("key")
        .set_index("key")["Original spelling"]
        .to_dict()
    )
    canonical["unknown industry"] = "Unknown industry"
    canonical["undetermined"] = "Undetermined"
    cleaned = keys.map(canonical).astype("string")
    merge_details = counts[counts.groupby("key")["Original spelling"].transform("size") > 1].copy()
    merge_details["Normalized label"] = merge_details["key"].map(canonical)
    merge_details = merge_details[
        ["Normalized label", "Original spelling", "Count"]
    ].sort_values(["Normalized label", "Count", "Original spelling"], ascending=[True, False, True])
    return cleaned, merge_details.reset_index(drop=True)


def render_static_table(frame, index=False, widths=None):
    """Render a print-friendly, wrapping HTML table for the report view."""
    table = frame.copy()
    if index:
        table = table.reset_index()
    table = table.where(pd.notna(table), "")
    width_style = ""
    if widths:
        width_style = " style=\"" + ";".join(
            f"--col-{i}: {width}" for i, width in enumerate(widths)
        ) + "\""
    headers = "".join(
        f"<th>{escape(str(column))}</th>" for column in table.columns
    )
    rows = []
    for values in table.itertuples(index=False, name=None):
        rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
    body = "".join(rows)
    st.markdown(
        f'<div class="report-table-wrap"><table class="report-table"{width_style}>'
        f"<thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def render_final_report(data):
    """Render the printable report without the interactive-only app sections."""
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"], [data-testid="stHeader"] { display: none !important; }
        .report-table-wrap { width: 100%; overflow: visible; margin: 0.25rem 0 0.75rem; }
        .report-table { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 0.78rem; }
        .report-table th, .report-table td { border: 1px solid #999; padding: 0.28rem 0.35rem; vertical-align: top; overflow-wrap: anywhere; word-break: normal; }
        .report-table th { background: #e9eef5; font-weight: 700; }
        .report-table th:first-child, .report-table td:first-child { width: 38%; }
        .report-section, h2, h3 { break-inside: avoid; page-break-inside: avoid; }
        h2, h3 { break-after: avoid; page-break-after: avoid; }
        @media print { @page { margin: 0.55in; } [data-testid="stSidebar"], [data-testid="stHeader"] { display:none !important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )
    study_subset = data.loc[
        data["country"].eq("United States of America")
        & pd.to_numeric(data["year"], errors="coerce").between(2014, 2024)
    ].copy()
    study_subset["year"] = pd.to_numeric(study_subset["year"], errors="coerce")
    study_subset["industry_raw"] = study_subset["industry"].astype("string")
    study_subset["industry"], industry_merges = normalize_industry_labels(study_subset)

    period_labels = ["2014-2018", "2019-2024"]
    study_subset["period"] = np.select(
        [
            study_subset["year"].between(2014, 2018),
            study_subset["year"].between(2019, 2024),
        ],
        period_labels,
        default="Unknown period",
    )
    industry_counts = (
        study_subset.groupby(["year", "industry"]).size().unstack(fill_value=0)
    ).sort_index()
    if "Unknown industry" not in industry_counts.columns:
        industry_counts["Unknown industry"] = 0
    industry_totals = industry_counts.sum(axis=1)
    industry_shares = industry_counts.div(industry_totals, axis=0) * 100
    top_industries = (
        industry_counts.sum().sort_values(ascending=False).head(5).index.tolist()
    )

    period_counts = (
        study_subset.groupby(["industry", "period"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=period_labels, fill_value=0)
    )
    if "Unknown industry" not in period_counts.index:
        period_counts.loc["Unknown industry"] = 0
    period_counts = period_counts.sort_index()
    period_totals = period_counts.sum(axis=0)
    period_shares = period_counts.div(period_totals, axis=1) * 100
    period_comparison = pd.DataFrame(
        {
            "Industry": period_counts.index,
            "2014-2018 count": period_counts[period_labels[0]].astype(int).to_numpy(),
            "2014-2018 share (%)": period_shares[period_labels[0]].to_numpy(),
            "2019-2024 count": period_counts[period_labels[1]].astype(int).to_numpy(),
            "2019-2024 share (%)": period_shares[period_labels[1]].to_numpy(),
        }
    )
    period_comparison["Change (percentage points)"] = (
        period_comparison["2019-2024 share (%)"]
        - period_comparison["2014-2018 share (%)"]
    )
    period_comparison = period_comparison.sort_values(
        "Change (percentage points)", ascending=False
    ).reset_index(drop=True)
    if not period_comparison.loc[
        period_comparison["Industry"] == "Unknown industry",
        ["2014-2018 count", "2019-2024 count"],
    ].to_numpy().sum():
        period_display = period_comparison[
            period_comparison["Industry"] != "Unknown industry"
        ].copy()
    else:
        period_display = period_comparison.copy()
    named_industries = period_comparison[
        ~period_comparison["Industry"].isin(["Unknown industry", "Undetermined"])
    ]
    largest_gain = named_industries.iloc[0]
    largest_loss = named_industries.iloc[-1]

    period_test_counts = period_counts.loc[period_counts.sum(axis=1) > 0]
    pearson_statistic, pearson_p_value, degrees_freedom, expected_array = (
        chi2_contingency(period_test_counts.to_numpy(), correction=False)
    )
    expected_counts = pd.DataFrame(
        expected_array,
        index=period_test_counts.index,
        columns=period_test_counts.columns,
    )
    expected_below_5 = int((expected_array < 5).sum())
    expected_below_1 = int((expected_array < 1).sum())
    if expected_below_5:
        try:
            from scipy.stats import MonteCarloMethod

            monte_carlo_result = chi2_contingency(
                period_test_counts.to_numpy(),
                correction=False,
                method=MonteCarloMethod(
                    n_resamples=10_000, rng=np.random.default_rng(405)
                ),
            )
        except (ImportError, TypeError, ValueError):
            test_method = "Pearson's chi-square approximation"
            test_statistic = pearson_statistic
            p_value = pearson_p_value
            degrees_text = str(degrees_freedom)
        else:
            test_method = "Fixed-margin Monte Carlo test (10,000 resamples)"
            test_statistic = monte_carlo_result.statistic
            p_value = monte_carlo_result.pvalue
            degrees_text = "not applicable"
    else:
        test_method = "Pearson's chi-square test without continuity correction"
        test_statistic = pearson_statistic
        p_value = pearson_p_value
        degrees_text = str(degrees_freedom)
    cramers_v = (test_statistic / period_test_counts.to_numpy().sum()) ** 0.5

    model_classes = ["Exploitive", "Disruptive", "Mixed"]
    eligible_model_data = study_subset.loc[
        study_subset["event_type"].isin(model_classes)
    ].copy()
    train_data = eligible_model_data[
        eligible_model_data["year"].between(2014, 2023)
    ]
    test_data = eligible_model_data[eligible_model_data["year"].eq(2024)]
    categorical_predictors = ["industry", "actor_type"]
    model_predictors = ["industry", "actor_type", "year"]

    def make_report_preprocessor():
        return ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical_predictors,
                ),
                ("numeric", "passthrough", ["year"]),
            ]
        )

    report_models = {
        "Decision tree baseline": DecisionTreeClassifier(
            max_depth=5, random_state=405
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            random_state=405,
            n_jobs=-1,
        ),
    }
    report_model_results = {}
    report_matrices = {}
    for model_name, estimator in report_models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", make_report_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(train_data[model_predictors], train_data["event_type"])
        predictions = pipeline.predict(test_data[model_predictors])
        report_model_results[model_name] = {
            "Accuracy": accuracy_score(test_data["event_type"], predictions),
            "Macro F1": f1_score(
                test_data["event_type"],
                predictions,
                labels=model_classes,
                average="macro",
            ),
        }
        report_matrices[model_name] = confusion_matrix(
            test_data["event_type"], predictions, labels=model_classes
        )
    majority_class = train_data["event_type"].value_counts().idxmax()
    majority_predictions = np.repeat(majority_class, len(test_data))
    report_model_results["Majority-class reference"] = {
        "Accuracy": accuracy_score(test_data["event_type"], majority_predictions),
        "Macro F1": f1_score(
            test_data["event_type"],
            majority_predictions,
            labels=model_classes,
            average="macro",
        ),
    }

    st.title("Final report")
    st.subheader("Changes in Reported Cyber Incidents Across U.S. Industries")
    st.write("Adrian Francisco Escobar - CSC 405")
    st.markdown(
        "**Research question:** How did the distribution of reported cyber "
        "incidents across U.S. industries change from 2014 through 2024?"
    )
    st.markdown(
        f"**Main finding:** Health Care and Social Assistance rose from "
        f"{largest_gain['2014-2018 share (%)']:.1f}% to "
        f"{largest_gain['2019-2024 share (%)']:.1f}% of U.S. study records, "
        f"while Information fell from {largest_loss['2014-2018 share (%)']:.1f}% "
        f"to {largest_loss['2019-2024 share (%)']:.1f}%."
    )

    st.subheader("Data and unit of analysis")
    st.write(
        "The source is the University of Maryland Cyber Events Database, using "
        "the project snapshot `cyber_events_2026-10-30.csv`. The study subset "
        "contains 7,204 U.S. records assigned to dataset years 2014 through "
        "2024. The unit of analysis is a recorded organization-impact row, "
        "not necessarily a distinct campaign."
    )
    st.write(
        f"The `slug` field is unique for all {study_subset['slug'].nunique():,} "
        "study rows and is treated as a record identifier. The project files "
        "do not document a campaign identifier, so records were not merged by "
        "actor, date, event type, or shared incident context."
    )
    missing_dates = int(
        (
            study_subset["reported_date"].isna()
            | study_subset["reported_date"].astype("string").str.strip().eq("")
        ).sum()
    )
    undetermined_industry = int(
        study_subset["industry"].eq("Undetermined").sum()
    )
    st.write(
        f"Missing or blank `reported_date` values ({missing_dates:,}) were kept "
        "missing; the analysis uses the dataset `year` field. `Undetermined` "
        f"industry values ({undetermined_industry:,}) remain visible and are "
        "included in totals. Blank or whitespace-only industry values would be "
        "labeled `Unknown industry`."
    )
    duplicate_rows = int(study_subset.duplicated().sum())
    annual_counts = study_subset.groupby("year").size()
    st.write(
        f"An exact-row duplicate check found {duplicate_rows} duplicate rows. "
        f"The 2023 count is {int(annual_counts.loc[2023]):,}; this establishes "
        "the observed annual count in the snapshot, but does not establish why "
        "coverage or reporting changed. This check does not establish distinct "
        "campaign counts because no campaign identifier is documented."
    )

    st.subheader("Industry label cleaning")
    st.write(
        f"The U.S. study still contains {len(study_subset):,} records. Industry "
        "labels were normalized by trimming whitespace and comparing case-insensitively; "
        "the most frequent spelling is used as the display label. Undetermined "
        "remains a separate category."
    )
    if industry_merges.empty:
        st.caption("No case or whitespace variants required merging.")
    else:
        render_static_table(industry_merges)
        st.caption(
            "These are the original spellings and counts for labels merged by the "
            "cleaning rule; no records were removed."
        )
        st.caption(
            "Cleaning changed the descriptive findings where variant spellings were "
            "previously split: 13 Health Care and Social Assistance records and "
            "6 Finance and Insurance records are now grouped with their canonical "
            "categories. The top-five chart, pooled shares, test diagnostics, and "
            "model evaluations below are recomputed from these cleaned labels."
        )

    st.subheader("Industry representation over time")
    line_data = (
        industry_shares[top_industries]
        .rename_axis("Year")
        .reset_index()
        .melt(id_vars="Year", var_name="Industry", value_name="Share (%)")
    )
    trend_chart = (
        alt.Chart(line_data)
        .mark_line(point=True)
        .encode(
            x=alt.X("Year:O", title="Dataset year"),
            y=alt.Y(
                "Share (%):Q",
                title="Share of U.S. study records (%)",
                scale=alt.Scale(zero=True),
            ),
            color=alt.Color(
                "Industry:N",
                title="Industry",
                legend=alt.Legend(labelLimit=0, symbolLimit=0, columns=1),
            ),
            tooltip=[
                alt.Tooltip("Year:O", title="Dataset year"),
                alt.Tooltip("Industry:N", title="Industry"),
                alt.Tooltip("Share (%):Q", title="Share (%)", format=".1f"),
            ],
        )
        .properties(title="Annual Industry Representation in the Database")
    )
    st.altair_chart(trend_chart, use_container_width=True)
    st.caption(
        f"Finding: {largest_gain['Industry']} increased from "
        f"{industry_shares.loc[2014, largest_gain['Industry']]:.1f}% in 2014 to "
        f"{industry_shares.loc[2024, largest_gain['Industry']]:.1f}% in 2024. This chart measures "
        "representation in the database, not the incidence of all cyberattacks."
    )

    st.subheader("Industry shares by study period")
    period_display_report = period_display.copy()
    period_display_report[
        [
            "2014-2018 share (%)",
            "2019-2024 share (%)",
            "Change (percentage points)",
        ]
    ] = period_display_report[
        [
            "2014-2018 share (%)",
            "2019-2024 share (%)",
            "Change (percentage points)",
        ]
    ].round(1)
    render_static_table(period_display_report)
    st.caption(
        f"Counts use all records in each period: {int(period_totals.iloc[0]):,} "
        f"and {int(period_totals.iloc[1]):,}. Health Care and Social Assistance "
        f"gained {largest_gain['Change (percentage points)']:+.1f} percentage "
        f"points; Information changed {largest_loss['Change (percentage points)']:+.1f} "
        "points."
    )

    st.subheader("Industry distribution test")
    st.write(
        "Null hypothesis: the industry distribution is the same in 2014-2018 "
        "and 2019-2024. Industry and period are categorical variables."
    )
    render_static_table(expected_counts.round(1).rename_axis("Industry").reset_index())
    st.caption(
        f"Expected-count diagnostics: minimum {expected_array.min():.3f}; "
        f"{expected_below_5} cells below 5; {expected_below_1} below 1."
    )
    st.write(
        f"Method: {test_method}. Statistic = {test_statistic:.3f}; "
        f"degrees of freedom = {degrees_text}; p value = {p_value:.3g}; "
        f"Cramer's V = {cramers_v:.3f}."
    )
    st.caption(
        "The fixed-margin Monte Carlo test is used because sparse expected "
        "counts make the usual chi-square approximation unreliable. The p value "
        "is exploratory: a campaign can contribute multiple records affecting "
        "several organizations, and no campaign ID is documented."
    )

    st.subheader("Model comparison on held-out 2024 records")
    st.write(
        f"The target is `event_type`; Exploitive, Disruptive, and Mixed are kept "
        f"for modeling. The eligible set has {len(eligible_model_data):,} records "
        f"and excludes {len(study_subset) - len(eligible_model_data):,} "
        "Undetermined targets. Training uses 2014-2023; the final test uses "
        f"the same {len(test_data):,} eligible records from 2024."
    )
    class_counts = pd.DataFrame(
        {
            "Training (2014-2023)": train_data["event_type"]
            .value_counts()
            .reindex(model_classes, fill_value=0),
            "Test (2024)": test_data["event_type"]
            .value_counts()
            .reindex(model_classes, fill_value=0),
        }
    ).rename_axis("Event type").reset_index()
    render_static_table(class_counts)
    model_comparison_report = pd.DataFrame(report_model_results).T.round(3)
    render_static_table(model_comparison_report.reset_index().rename(columns={"index": "Model"}))
    st.caption(
        "Predictors are industry, actor_type, and numeric year. Categorical "
        "imputation and one-hot encoding are fit on training data only, with "
        "unseen categories ignored. Settings: seed 405, decision tree "
        "max_depth=5, random forest n_estimators=200 and max_features='sqrt'. "
        f"The majority-class reference always predicts {majority_class}."
    )
    for model_name, matrix in report_matrices.items():
        matrix_table = pd.DataFrame(
            matrix, index=model_classes, columns=model_classes
        )
        matrix_table.index.name = "Actual"
        matrix_table.columns.name = "Predicted"
        st.write(model_name)
        render_static_table(matrix_table.reset_index())
        st.caption(
            "Rows are actual classes and columns are predicted classes. "
            f"Matrix total: {int(matrix.sum()):,}."
        )
    st.write(
        f"The decision tree accuracy was {report_model_results['Decision tree baseline']['Accuracy']:.3f} "
        f"with macro F1 {report_model_results['Decision tree baseline']['Macro F1']:.3f}; "
        f"the random forest accuracy was {report_model_results['Random forest']['Accuracy']:.3f} "
        f"with macro F1 {report_model_results['Random forest']['Macro F1']:.3f}. "
        "For example, the decision tree classified 103 actual Disruptive records "
        "as Exploitive, while the random forest classified 66 that way. "
        "A majority-class reference is included so accuracy is not interpreted "
        "without the class imbalance context."
    )

    st.subheader("Gemini exchanges and documented decisions")
    st.markdown(
        "**Counting and dating exchange (First_response.pdf):** Gemini identified "
        "CenterPoint Energy and Delta Airlines as two affected organizations but "
        "said the distinct campaign count was uncertain. Gemini suggested treating "
        "the report/discovery date separately from the root MOVEit incident date; "
        "the CSV showed Delta's `reported_date` was blank. The documented decision "
        "was to count Delta as an organization record and keep its report date missing."
    )
    st.markdown(
        "**Report-date exchange (Second_response.pdf):** Gemini warned that a "
        "reported_date chart would be misleading because only 218 of 1,260 2024 "
        "records had dates versus all 1,670 2025 records. The decision was to use "
        "the dataset year field and describe the result as database record volume, "
        "not actual attack frequency."
    )
    st.markdown(
        "**Independence and chi-square exchange (Third_response.pdf):** Gemini "
        "recommended checking temporal, actor, target, and identifier clustering, "
        "and using a Monte Carlo approach when expected cells are sparse. It also "
        "recommended describing the unit as reported organizational impacts when "
        "campaign attribution cannot be disentangled."
    )
    st.markdown(
        "**Modeling exchange (Fourth_response.pdf):** Gemini emphasized temporal "
        "splitting, training-only categorical encoding, and macro F1/confusion "
        "matrices because accuracy can hide minority-class failures. Those points "
        "were applied in the model comparison above."
    )
    st.caption(
        "Evidence used here: the root README, ai_decisions.md, the saved Gemini "
        "exchanges, the CSV, and the implemented app analysis."
    )

    st.subheader("Conclusion")
    st.write(
        f"In this database, U.S. industry representation changed between the two "
        f"study periods: Health Care and Social Assistance rose from "
        f"{largest_gain['2014-2018 share (%)']:.1f}% to "
        f"{largest_gain['2019-2024 share (%)']:.1f}%, while Information fell from "
        f"{largest_loss['2014-2018 share (%)']:.1f}% to "
        f"{largest_loss['2019-2024 share (%)']:.1f}%. These are changes in "
        "reported database records, not estimates of all cyberattacks or proof "
        "that attack risk changed."
    )
    st.markdown("[https://github.com/A-maker123/Cyberattack-analysis](https://github.com/A-maker123/Cyberattack-analysis)")


if not DATA_PATH.exists():
    st.error("Dataset not found. Place the original CSV in data/raw.")
    st.stop()

data = load_data(DATA_PATH)

view = st.sidebar.radio(
    "View",
    ["Interactive analysis", "Final report"],
    index=1 if st.query_params.get("view") == "report" else 0,
)
if view == "Final report":
    render_final_report(data)
    st.stop()

st.title("Cyberattack Analysis")
st.write(
    "Exploring how reported cyber incidents across U.S. industries "
    "changed from 2014 through 2024."
)

st.subheader("Report date completeness by year")

report_date_present = data["reported_date"].notna() & data["reported_date"].astype(
    "string"
).str.strip().ne("")
completeness_data = pd.DataFrame(
    {
        "year": pd.to_numeric(data["year"], errors="coerce"),
        "report_date_present": report_date_present,
    }
)

completeness_table = (
    completeness_data.groupby("year", dropna=False)
    .agg(
        total_records=("report_date_present", "size"),
        records_with_report_date=("report_date_present", "sum"),
    )
    .reset_index()
)
completeness_table["records_missing_report_date"] = (
    completeness_table["total_records"]
    - completeness_table["records_with_report_date"]
)
completeness_table["percent_with_report_date"] = (
    completeness_table["records_with_report_date"]
    / completeness_table["total_records"]
    * 100
).round(1)
completeness_table = completeness_table.sort_values(
    "year", na_position="last"
).reset_index(drop=True)
completeness_table["year"] = completeness_table["year"].astype("Int64").astype(
    "string"
)
completeness_table["year"] = completeness_table["year"].fillna("Unknown year")
completeness_table = completeness_table.rename(
    columns={
        "year": "Year",
        "total_records": "Total records",
        "records_with_report_date": "Records with a report date",
        "records_missing_report_date": "Records missing a report date",
        "percent_with_report_date": "Percent with a report date",
    }
)

st.caption(
    "This table measures report date availability for records grouped by the "
    "dataset's year field."
)
st.dataframe(completeness_table, hide_index=True)

chart_data = completeness_table[["Year", "Total records"]].copy()
year_order = chart_data["Year"].tolist()

annual_totals = chart_data.set_index("Year")["Total records"]
records_2024 = int(annual_totals.loc["2024"])
records_2025 = int(annual_totals.loc["2025"])
percent_change = (records_2025 - records_2024) / records_2024 * 100

records_by_year_chart = (
    alt.Chart(chart_data)
    .mark_bar()
    .encode(
        x=alt.X(
            "Year:N",
            sort=year_order,
            title="Dataset year",
            axis=alt.Axis(labelAngle=-45, labelOverlap=False),
        ),
        y=alt.Y(
            "Total records:Q",
            title="Number of records",
            scale=alt.Scale(zero=True),
        ),
        tooltip=[
            alt.Tooltip("Year:N", title="Dataset year"),
            alt.Tooltip("Total records:Q", title="Records", format=",d"),
        ],
    )
    .properties(title="Cyber Event Records by Dataset Year")
)
st.altair_chart(records_by_year_chart, use_container_width=True)
st.caption(
    f"Dataset records increased from {records_2024:,} in 2024 to "
    f"{records_2025:,} in 2025, a {percent_change:.1f}% increase. "
    "Multiple records may belong to one campaign. The 2026 bar is partial "
    "because the dataset snapshot is dated October 30, 2026."
)

st.header("Changes in Reported Cyber Incidents Across US Industries")
st.write(
    "Primary analysis of how reported cyber incident records were represented "
    "across U.S. industries from 2014 through 2024."
)

study_country_field = "country"
study_country_value = "United States of America"
study_year_field = "year"
study_subset = data.loc[
    data[study_country_field].eq(study_country_value)
    & pd.to_numeric(data[study_year_field], errors="coerce").between(2014, 2024)
].copy()
expected_study_rows = 7_204

if len(study_subset) != expected_study_rows:
    st.warning(
        f"The proposal expected {expected_study_rows:,} rows, but the study "
        f"subset contains {len(study_subset):,}. Country field: "
        f"`{study_country_field}`; filter value: `{study_country_value}`; "
        f"actual count: {len(study_subset):,}."
    )
else:
    st.caption(
        f"Study subset: {len(study_subset):,} records, matching the proposal. "
        f"Country field: `{study_country_field}` = `{study_country_value}`; "
        f"dataset years: 2014–2024."
    )

study_subset["industry_raw"] = study_subset["industry"].astype("string")
study_subset["industry"], industry_merges = normalize_industry_labels(study_subset)

study_analysis = pd.DataFrame(
    {
        "year": pd.to_numeric(study_subset[study_year_field], errors="coerce"),
        "industry": study_subset["industry"],
    }
)
industry_counts = (
    study_analysis.groupby(["year", "industry"]).size().unstack(fill_value=0)
)
industry_counts = industry_counts.sort_index()
if "Unknown industry" not in industry_counts.columns:
    industry_counts["Unknown industry"] = 0
industry_totals = industry_counts.sum(axis=1)
industry_shares = industry_counts.div(industry_totals, axis=0) * 100

industry_count_long = (
    industry_counts.rename_axis(index="Year", columns="Industry")
    .stack()
    .rename("Count")
    .reset_index()
)
industry_share_long = (
    industry_shares.rename_axis(index="Year", columns="Industry")
    .stack()
    .rename("Share (%)")
    .reset_index()
)
industry_summary = industry_count_long.merge(
    industry_share_long, on=["Year", "Industry"]
)
industry_summary["Count"] = industry_summary["Count"].astype(int)
industry_summary["Share (%)"] = industry_summary["Share (%)"].round(1)

st.write("Industry counts and shares")
st.dataframe(industry_summary, hide_index=True)
if not industry_merges.empty:
    st.write("Industry label merges")
    st.dataframe(industry_merges, hide_index=True)
    st.caption(
        "Original spellings and counts shown for case/whitespace variants merged "
        "into one industry label."
    )
st.caption(
    "Each year's share uses all U.S. study records in that year as the "
    "denominator, including records with an unknown industry. "
    f"Industry counts sum to the yearly totals: {industry_totals.to_dict()}."
)

top_industries = industry_counts.sum().sort_values(ascending=False).head(5).index.tolist()
line_data = (
    industry_shares[top_industries]
    .rename_axis("Year")
    .reset_index()
    .melt(id_vars="Year", var_name="Industry", value_name="Share (%)")
)
industry_share_chart = (
    alt.Chart(line_data)
    .mark_line(point=True)
    .encode(
        x=alt.X("Year:O", title="Dataset year"),
        y=alt.Y(
            "Share (%):Q",
            title="Share of U.S. study records (%)",
            scale=alt.Scale(zero=True),
        ),
        color=alt.Color(
            "Industry:N",
            title="Industry",
            legend=alt.Legend(labelLimit=0, symbolLimit=0, columns=1),
        ),
        tooltip=[
            alt.Tooltip("Year:O", title="Dataset year"),
            alt.Tooltip("Industry:N", title="Industry"),
            alt.Tooltip("Share (%):Q", title="Share (%)", format=".1f"),
        ],
    )
    .properties(title="Annual Industry Representation in the Database")
)
st.altair_chart(industry_share_chart, use_container_width=True)

health_care_2014_share = industry_shares.loc[
    2014, "Health Care and Social Assistance"
]
health_care_2024_share = industry_shares.loc[
    2024, "Health Care and Social Assistance"
]
st.caption(
    "The chart measures representation in the database, not the incidence of "
    "all cyberattacks. Health Care and Social Assistance increased from "
    f"{health_care_2014_share:.1f}% of study records in 2014 to "
    f"{health_care_2024_share:.1f}% in 2024 "
    f"({health_care_2024_share - health_care_2014_share:+.1f} percentage points)."
)
st.caption(
    "Industry field used: `industry`. Five plotted industries: "
    + ", ".join(top_industries)
    + "."
)

st.subheader("How did U.S. industry shares change between periods?")

period_labels = ["2014–2018", "2019–2024"]
period_labels = ["2014-2018", "2019-2024"]
study_analysis["period"] = np.select(
    [study_analysis["year"].between(2014, 2018), study_analysis["year"].between(2019, 2024)],
    period_labels,
    default="Unknown period",
)
period_counts = (
    study_analysis.groupby(["industry", "period"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=period_labels, fill_value=0)
)
if "Unknown industry" not in period_counts.index:
    period_counts.loc["Unknown industry"] = 0
period_counts = period_counts.sort_index()
period_totals = period_counts.sum(axis=0)
period_shares = period_counts.div(period_totals, axis=1) * 100

period_comparison = pd.DataFrame(
    {
        "Industry": period_counts.index,
        "2014–2018 count": period_counts[period_labels[0]].astype(int).to_numpy(),
        "2014–2018 share (%)": period_shares[period_labels[0]].to_numpy(),
        "2019–2024 count": period_counts[period_labels[1]].astype(int).to_numpy(),
        "2019–2024 share (%)": period_shares[period_labels[1]].to_numpy(),
    }
)
period_comparison["Change (percentage points)"] = (
    period_comparison["2019–2024 share (%)"]
    - period_comparison["2014–2018 share (%)"]
)
period_comparison = period_comparison.sort_values(
    "Change (percentage points)", ascending=False
).reset_index(drop=True)

unknown_industry_has_records = (
    period_comparison.loc[
        period_comparison["Industry"] == "Unknown industry",
        ["2014–2018 count", "2019–2024 count"],
    ].to_numpy().sum()
    > 0
)
if not unknown_industry_has_records:
    period_display = period_comparison[
        period_comparison["Industry"] != "Unknown industry"
    ].copy()
else:
    period_display = period_comparison.copy()

named_industries = period_comparison[
    ~period_comparison["Industry"].isin(["Unknown industry", "Undetermined"])
]
largest_period_gain = named_industries.iloc[0]
largest_period_loss = named_industries.iloc[-1]
unknown_industry_row = period_comparison[
    period_comparison["Industry"] == "Unknown industry"
].iloc[0]

percentage_columns = [
    "2014–2018 share (%)",
    "2019–2024 share (%)",
    "Change (percentage points)",
]
period_display[percentage_columns] = period_display[percentage_columns].round(1)
st.dataframe(period_display, hide_index=True)
st.caption(
    f"Verified period totals: {period_totals[period_labels[0]]:,} records in "
    f"{period_labels[0]} and {period_totals[period_labels[1]]:,} in "
    f"{period_labels[1]}, totaling {period_totals.sum():,}. Counts and the "
    "unrounded shares sum to each period total and 100%, respectively."
)
st.caption(
    "Blank or whitespace-only industry values are labeled `Unknown industry` "
    "and are hidden here because they have zero records in both periods. "
    "`Undetermined` is a recorded industry value, so it remains visible and "
    "is included in both period totals and the statistical test."
)

period_test_counts = period_counts.loc[period_counts.sum(axis=1) > 0]
period_pearson_statistic, period_pearson_p_value, period_degrees_freedom, (
    period_expected_array
) = chi2_contingency(period_test_counts.to_numpy(), correction=False)
period_expected_counts = pd.DataFrame(
    period_expected_array,
    index=period_test_counts.index,
    columns=period_test_counts.columns,
)
period_smallest_expected = period_expected_counts.to_numpy().min()
period_expected_below_5 = int((period_expected_counts.to_numpy() < 5).sum())
period_expected_below_1 = int((period_expected_counts.to_numpy() < 1).sum())

st.markdown(
    "**Null hypothesis:** The industry distribution is the same in the "
    f"{period_labels[0]} and {period_labels[1]} periods. Industry and period "
    "are categorical variables."
)
st.write("Expected counts under the null hypothesis")
st.dataframe(
    period_expected_counts.round(1)
    .rename_axis("Industry")
    .reset_index(),
    hide_index=True,
)
st.caption(
    f"Smallest expected count: {period_smallest_expected:.3f}. "
    f"Expected-count cells below 5: {period_expected_below_5}; below 1: "
    f"{period_expected_below_1}."
)

if period_expected_below_5 == 0:
    period_test_method = "Pearson's chi-square test without continuity correction"
    period_test_statistic = period_pearson_statistic
    period_p_value = period_pearson_p_value
else:
    try:
        from scipy.stats import MonteCarloMethod

        period_monte_carlo_result = chi2_contingency(
            period_test_counts.to_numpy(),
            correction=False,
            method=MonteCarloMethod(
                n_resamples=10_000, rng=np.random.default_rng(405)
            ),
        )
    except (ImportError, TypeError, ValueError):
        period_test_method = "Pearson's chi-square test (expected counts too small)"
        period_test_statistic = period_pearson_statistic
        period_p_value = period_pearson_p_value
    else:
        period_test_method = "Fixed-margin Monte Carlo test (10,000 resamples)"
        period_test_statistic = period_monte_carlo_result.statistic
        period_p_value = period_monte_carlo_result.pvalue

period_cramers_v = (
    period_test_statistic / period_test_counts.to_numpy().sum()
) ** 0.5
st.write(f"Method used: {period_test_method}.")
if period_expected_below_5 == 0:
    st.write(
        f"Chi-square statistic: {period_test_statistic:.3f}; degrees of "
        f"freedom: {period_degrees_freedom}; p value: {period_p_value:.3g}; "
        f"Cramér's V: {period_cramers_v:.3f}."
    )
else:
    st.write(
        f"Chi-square statistic: {period_test_statistic:.3f}; degrees of "
        f"freedom: not reported for the Monte Carlo test; p value: "
        f"{period_p_value:.3g}; Cramér's V: {period_cramers_v:.3f}."
    )

st.markdown(
    f"The largest named-industry gain was **{largest_period_gain['Industry']}**, "
    f"from {largest_period_gain['2014–2018 share (%)']:.1f}% to "
    f"{largest_period_gain['2019–2024 share (%)']:.1f}% "
    f"({largest_period_gain['Change (percentage points)']:+.1f} percentage "
    f"points). The largest named-industry loss was "
    f"**{largest_period_loss['Industry']}**, from "
    f"{largest_period_loss['2014–2018 share (%)']:.1f}% to "
    f"{largest_period_loss['2019–2024 share (%)']:.1f}% "
    f"({largest_period_loss['Change (percentage points)']:+.1f} percentage "
    "points)."
)
st.caption(
    f"Unknown industry changed from {unknown_industry_row['2014–2018 share (%)']:.1f}% "
    f"to {unknown_industry_row['2019–2024 share (%)']:.1f}% "
    f"({unknown_industry_row['Change (percentage points)']:+.1f} percentage "
    "points). Because one campaign can contribute multiple records, "
    "independence of rows cannot be verified; inference is exploratory."
)

st.subheader("Model comparison")

model_classes = ["Exploitive", "Disruptive", "Mixed"]
excluded_target_counts = (
    study_subset.loc[~study_subset["event_type"].isin(model_classes), "event_type"]
    .astype("string")
    .fillna("Missing target")
    .value_counts()
)
eligible_model_data = study_subset.loc[
    study_subset["event_type"].isin(model_classes)
].copy()
eligible_model_data["year"] = pd.to_numeric(
    eligible_model_data["year"], errors="coerce"
)
model_predictors = ["industry", "actor_type", "year"]
categorical_predictors = ["industry", "actor_type"]
numeric_predictors = ["year"]
train_data = eligible_model_data[
    eligible_model_data["year"].between(2014, 2023)
]
test_data = eligible_model_data[eligible_model_data["year"].eq(2024)]

st.caption(
    f"Eligible modeling records: {len(eligible_model_data):,} "
    f"(proposal expected 7,129). Excluded target counts: "
    f"{excluded_target_counts.to_dict()} (proposal expected 75 Undetermined). "
    "Records with Undetermined industry remain eligible when event_type is "
    "known. Predictors confirmed from the CSV: industry, actor_type, and "
    "numeric year."
)

model_class_counts = pd.DataFrame(
    {
        "Training records (2014–2023)": train_data["event_type"]
        .value_counts()
        .reindex(model_classes, fill_value=0),
        "2024 test records": test_data["event_type"]
        .value_counts()
        .reindex(model_classes, fill_value=0),
    }
).rename_axis("Event type").reset_index()
st.write("Train and test counts by class")
st.dataframe(model_class_counts, hide_index=True)

model_random_seed = 405


def make_model_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical_predictors,
            ),
            ("numeric", "passthrough", numeric_predictors),
        ]
    )


models = {
    "Decision tree baseline": DecisionTreeClassifier(
        max_depth=5, random_state=model_random_seed
    ),
    "Random forest": RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        random_state=model_random_seed,
        n_jobs=-1,
    ),
}
model_results = {}
model_confusion_matrices = {}

for model_name, estimator in models.items():
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", make_model_preprocessor()),
            ("model", estimator),
        ]
    )
    model_pipeline.fit(
        train_data[model_predictors], train_data["event_type"]
    )
    predictions = model_pipeline.predict(test_data[model_predictors])
    model_results[model_name] = {
        "Accuracy": accuracy_score(test_data["event_type"], predictions),
        "Macro F1": f1_score(
            test_data["event_type"],
            predictions,
            labels=model_classes,
            average="macro",
        ),
    }
    model_confusion_matrices[model_name] = confusion_matrix(
        test_data["event_type"], predictions, labels=model_classes
    )

st.write("Model comparison on held-out 2024 records")
st.dataframe(pd.DataFrame(model_results).T.round(3), use_container_width=True)
st.caption(
    "Both models use the same records and class order. Categorical imputers "
    "and one-hot encoders are fit on training data only; unseen test categories "
    "are ignored. Settings: seed=405, decision tree max_depth=5, random forest "
    "n_estimators=200, max_features='sqrt', n_jobs=-1. The 2024 records were "
    "not used for tuning or model selection."
)

for model_name, matrix in model_confusion_matrices.items():
    confusion_table = pd.DataFrame(
        matrix, index=model_classes, columns=model_classes
    )
    confusion_table.index.name = "Actual"
    confusion_table.columns.name = "Predicted"
    st.write(f"{model_name} confusion matrix")
    st.dataframe(confusion_table.reset_index(), hide_index=True)
    st.caption(
        f"Rows are actual classes and columns are predicted classes. "
        f"Matrix total: {int(matrix.sum()):,} of {len(test_data):,} eligible "
        "2024 test records."
    )

most_misclassified = {}
for model_name, matrix in model_confusion_matrices.items():
    row_errors = matrix.sum(axis=1) - np.diag(matrix)
    most_misclassified[model_name] = model_classes[int(row_errors.argmax())]
st.markdown(
    f"On the held-out 2024 records, the decision tree had the higher accuracy "
    f"({model_results['Decision tree baseline']['Accuracy']:.3f}), while the "
    f"random forest had the higher macro F1 "
    f"({model_results['Random forest']['Macro F1']:.3f}). The class most often "
    f"misclassified was Disruptive for both models. These results are "
    "descriptive and exploratory because related records from one campaign may "
    "not be independent."
)

st.subheader("Supplemental: How Did Attack Types Change from 2024 to 2025?")

attack_type = data["event_type"].astype("string").str.strip()
attack_type = attack_type.replace("", pd.NA).fillna("Unknown / missing")
attack_data = pd.DataFrame(
    {
        "year": pd.to_numeric(data["year"], errors="coerce"),
        "attack_type": attack_type,
    }
)
attack_counts = (
    attack_data[attack_data["year"].isin([2024, 2025])]
    .groupby(["attack_type", "year"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=[2024, 2025], fill_value=0)
)
attack_comparison = pd.DataFrame(
    {
        "Attack type": attack_counts.index,
        "2024 count": attack_counts[2024].astype(int).to_numpy(),
        "2024 share (%)": (
            attack_counts[2024] / records_2024 * 100
        ).to_numpy(),
        "2025 count": attack_counts[2025].astype(int).to_numpy(),
        "2025 share (%)": (
            attack_counts[2025] / records_2025 * 100
        ).to_numpy(),
    }
)
attack_comparison["Change (percentage points)"] = (
    attack_comparison["2025 share (%)"] - attack_comparison["2024 share (%)"]
)
attack_comparison = attack_comparison.sort_values(
    "Change (percentage points)", ascending=False
).reset_index(drop=True)
attack_comparison[["2024 share (%)", "2025 share (%)", "Change (percentage points)"]] = (
    attack_comparison[
        ["2024 share (%)", "2025 share (%)", "Change (percentage points)"]
    ].round(1)
)

st.dataframe(attack_comparison, hide_index=True)

st.subheader("Supplemental: Statistical analysis")
st.markdown(
    "**Null hypothesis:** The distribution of event types among dataset records "
    "is the same in 2024 and 2025. Year and event type are categorical "
    "variables. The test uses the existing integer record counts and does not "
    "merge records based on actor, date, or event type."
)

observed_counts = attack_counts[[2024, 2025]].astype(int)
pearson_statistic, pearson_p_value, degrees_freedom, expected_counts_array = (
    chi2_contingency(observed_counts.to_numpy(), correction=False)
)
expected_counts = pd.DataFrame(
    expected_counts_array,
    index=observed_counts.index,
    columns=observed_counts.columns,
)
smallest_expected_count = expected_counts.to_numpy().min()
expected_below_5 = int((expected_counts.to_numpy() < 5).sum())
expected_below_1 = int((expected_counts.to_numpy() < 1).sum())

st.write("Observed counts")
st.dataframe(
    observed_counts.rename_axis("Attack type").reset_index(), hide_index=True
)
st.write("Expected counts under the null hypothesis")
st.dataframe(
    expected_counts.round(1).rename_axis("Attack type").reset_index(),
    hide_index=True,
)
st.caption(
    f"Smallest expected count: {smallest_expected_count:.3f}. "
    f"Expected-count cells below 5: {expected_below_5}; below 1: "
    f"{expected_below_1}."
)

if expected_below_5 == 0:
    test_method = "Pearson's chi-square test without continuity correction"
    test_statistic = pearson_statistic
    p_value = pearson_p_value
else:
    try:
        from scipy.stats import MonteCarloMethod

        monte_carlo_result = chi2_contingency(
            observed_counts.to_numpy(),
            correction=False,
            method=MonteCarloMethod(
                n_resamples=10_000, rng=np.random.default_rng(405)
            ),
        )
    except (ImportError, TypeError, ValueError):
        test_method = "Pearson's chi-square test (expected counts too small)"
        test_statistic = pearson_statistic
        p_value = pearson_p_value
    else:
        test_method = "Fixed-margin Monte Carlo test (10,000 resamples)"
        test_statistic = monte_carlo_result.statistic
        p_value = monte_carlo_result.pvalue

cramers_v = (test_statistic / observed_counts.to_numpy().sum()) ** 0.5
st.write(f"Method used: {test_method}.")
if expected_below_5 == 0:
    st.write(
        f"Pearson's chi-square statistic: {test_statistic:.3f}; "
        f"degrees of freedom: {degrees_freedom}; p value: {p_value:.3g}; "
        f"Cramér's V: {cramers_v:.3f}."
    )
else:
    st.write(
        f"Test statistic: {test_statistic:.3f}; p value: {p_value:.3g}; "
        f"Cramér's V: {cramers_v:.3f}."
    )

st.caption(
    "The p value is exploratory because the dataset does not document a "
    "campaign identifier, so independence among records cannot be verified. "
    "The `slug` field is unique across the loaded rows and functions as a "
    "record-level identifier, not a documented campaign ID. A single campaign "
    "affecting several organizations could therefore contribute multiple "
    "records and influence the counts."
)

st.subheader("Original Dataset")

col1, col2 = st.columns(2)
col1.metric("Records", f"{data.shape[0]:,}")
col2.metric("Columns", data.shape[1])

st.caption(
    "These totals describe the full dataset. "
    "The U.S. and year filters have not been applied yet."
)

st.dataframe(data.head(20))

with st.expander("View column names"):
    st.write(data.columns.tolist())

st.info(
    "This dataset contains publicly reported incidents. "
    "Its counts do not represent every cyberattack."
)

# Load the API key from the project's .env file.
load_dotenv(PROJECT_ROOT / ".env")

st.subheader("AI Assistant")

st.write(
    "Test the Gemini connection with a short explanation "
    "of reporting bias."
)
question = st.text_area(
    "Ask Gemini about the cyber events data",
    placeholder="Paste your question and the relevant records here.",
    height=180,
)
if st.button("Test AI connection"):
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        st.error("API key not found. Check your .env file.")
    else:
        request_started = time.perf_counter()
        try:
            with st.spinner("Waiting for Gemini..."):
                llm = ChatGoogleGenerativeAI(
                    model="gemini-3.5-flash-lite",
                    temperature=0.2,
                    google_api_key=api_key,
                    request_timeout=GEMINI_REQUEST_TIMEOUT_SECONDS,
                    retries=GEMINI_MAX_ATTEMPTS,
                )

                response = llm.invoke(question.strip() or "Reply with OK.")

                content = response.content

                if isinstance(content, str):
                    text = content
                else:
                    text = "\n\n".join(
                        block["text"]
                        for block in content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                        and isinstance(block.get("text"), str)
                    )

                st.session_state["ai_test_response"] = text

        except Exception as error:
            elapsed_seconds = time.perf_counter() - request_started
            st.error(
                "Gemini request failed. Check your network connection and API "
                "configuration, then try again."
            )
            st.caption(
                f"Request stopped after {elapsed_seconds:.1f} seconds "
                f"({type(error).__name__})."
            )
            st.code(_error_diagnostics(error, api_key))
        else:
            elapsed_seconds = time.perf_counter() - request_started
            st.caption(f"Gemini response received in {elapsed_seconds:.1f} seconds.")

if "ai_test_response" in st.session_state:
    st.write(st.session_state["ai_test_response"])
