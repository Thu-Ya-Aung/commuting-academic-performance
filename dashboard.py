# dashboard.py
# Commuting Patterns & Academic Performance — Interactive Analysis Dashboard
#
# Author  : Thu Ya Aung
# Project : Does Your Commute Affect Your Grades?
#           An analysis of commuting patterns and academic performance
#           among university students in Bangkok.
#
# Description:
#   Main Streamlit dashboard. Covers five analytical sections:
#   Demographics, Commuting Insights, Academic Impact,
#   Correlation Analysis, and Predictive Modeling (Linear Regression
#   and Decision Tree Regressor).
#
# Usage:
#   streamlit run dashboard.py
#
# Requirements:
#   commute_cleaned.xlsx must be in the same folder.
#   Run data_cleaning.py first if you only have the raw dataset.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import warnings

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# Filename of the cleaned dataset (must be in the same folder as this script)
CLEAN_FILE = "commute_cleaned.xlsx"

FEATURE_COLS = [
    "commute_time_mins", "distance_km", "daily_transport_cost_thb",
    "num_transfers", "commute_stress", "overall_stress",
    "travel_fatigue_impact", "academic_satisfaction",
    "daily_study_hours", "late_due_to_commute", "missed_classes_commute",
]

FEATURE_LABELS = {
    "commute_time_mins":        "Commute Time",
    "distance_km":              "Distance (km)",
    "daily_transport_cost_thb": "Daily Cost",
    "num_transfers":            "Num Transfers",
    "commute_stress":           "Commute Stress",
    "overall_stress":           "Overall Stress",
    "travel_fatigue_impact":    "Fatigue Impact",
    "academic_satisfaction":    "Academic Satisfaction",
    "daily_study_hours":        "Study Hours",
    "late_due_to_commute":      "Times Late",
    "missed_classes_commute":   "Missed Classes",
}

CORR_COLS = FEATURE_COLS + ["gpa"]

YEAR_ORDER   = ["1st Year", "2nd Year", "3rd Year", "4th Year"]
BUDGET_ORDER = [
    "Less than 5,000", "5,000-10,000",
    "10,001-15,000", "15,001-20,000", "More than 20,001",
]
STRESS_LABELS = {
    1: "1 - Very Low", 2: "2 - Low", 3: "3 - Moderate",
    4: "4 - High",     5: "5 - Very High",
}
LATE_LABELS   = {0: "Never", 1: "1-2 times", 2: "3-5 times", 3: "More than 5"}
MISSED_LABELS = {0: "Never", 1: "1-2 times", 2: "3-5 times", 3: "More than 5"}


# ── DATA LOADING ──────────────────────────────────────────────────────────────

@st.cache_data  # cache result so the file is only read once per session
def load_data() -> pd.DataFrame:
    """Load the pre-cleaned dataset. Run data_cleaning.py first if needed."""
    df = pd.read_excel(CLEAN_FILE)
    # Restore categorical order for commute_bracket — Excel does not preserve it
    bracket_order = ["0-10 min", "11-20 min", "21-40 min", "40+ min"]
    if "commute_bracket" in df.columns:
        df["commute_bracket"] = pd.Categorical(
            df["commute_bracket"], categories=bracket_order, ordered=True
        )
    if "response_date" in df.columns:
        df["response_date"] = pd.to_datetime(df["response_date"]).dt.date
    return df


# ── MODELING FUNCTIONS ────────────────────────────────────────────────────────

def prepare_model_data(df: pd.DataFrame):
    """Shared data prep: exclude freshers, drop NAs, scale features, split."""
    # Freshers (GPA = 0) have no exam result yet — exclude them from GPA prediction
    df_model = df[df["gpa"] > 0][FEATURE_COLS + ["gpa"]].dropna()
    X = df_model[FEATURE_COLS]   # input features (11 commuting/stress variables)
    y = df_model["gpa"]          # target variable: GPA

    # Min-Max scaling: rescale every feature to [0, 1] so large-range features
    # (e.g. cost in THB) don't dominate small-range ones (e.g. stress 1-5)
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLS)

    # 80% of data trains the model, 20% is held out to evaluate on unseen records
    # random_state=42 ensures the same split on every run (reproducibility)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


@st.cache_data
def run_regression(df: pd.DataFrame):
    """Train and evaluate a Multiple Linear Regression model."""
    X_train, X_test, y_train, y_test = prepare_model_data(df)

    model = LinearRegression()
    model.fit(X_train, y_train)    # learn best-fit coefficients from training data
    y_pred = model.predict(X_test) # apply learned formula to unseen test records

    r2  = r2_score(y_test, y_pred)           # proportion of GPA variance explained
    mae = mean_absolute_error(y_test, y_pred) # average prediction error in GPA points

    # model.coef_ holds one weight per feature — positive = raises GPA, negative = lowers it
    coef_df = pd.DataFrame({
        "Feature":     [FEATURE_LABELS[f] for f in FEATURE_COLS],
        "Coefficient": model.coef_,
    }).sort_values("Coefficient", ascending=False)  # sorted largest → smallest influence

    # Side-by-side table of actual vs model-predicted GPA for the test set
    results_df = pd.DataFrame({
        "Actual GPA":    y_test.values,
        "Predicted GPA": y_pred.round(2),
    })

    return r2, mae, coef_df, results_df


@st.cache_data
def run_decision_tree(df: pd.DataFrame):
    """Train and evaluate a Decision Tree Regressor."""
    X_train, X_test, y_train, y_test = prepare_model_data(df)

    # max_depth=3: tree can ask at most 3 yes/no questions before predicting
    # min_samples_leaf=10: no leaf node can represent fewer than 10 records
    # Both parameters prevent overfitting on this relatively small dataset
    model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # feature_importances_: how much each feature reduced prediction error across all splits
    # Values sum to 1.0 — higher means more influential in the tree's decisions
    importance_df = pd.DataFrame({
        "Feature":    [FEATURE_LABELS[f] for f in FEATURE_COLS],
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    results_df = pd.DataFrame({
        "Actual GPA":    y_test.values,
        "Predicted GPA": y_pred.round(2),
    })

    return r2, mae, importance_df, results_df, model


# ── PAGE: OVERVIEW ────────────────────────────────────────────────────────────

def page_overview(df: pd.DataFrame) -> None:
    st.title("Commuting Patterns & Academic Performance")
    st.subheader("Does Your Commute Affect Your Grades?")

    st.markdown(
        "This dashboard presents an analysis of how commuting patterns relate to "
        "the academic performance and well-being of university students in Bangkok. "
        "Data was collected via a Google Forms survey distributed to students at "
        "Siam University."
    )

    st.divider()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Responses",    f"{len(df)}")
    c2.metric("Average GPA",        f"{df[df['gpa'] > 0]['gpa'].mean():.2f}", "excl. freshers")
    c3.metric("Median Commute",     f"{int(df['commute_time_mins'].median())} min", "one-way")
    c4.metric("Avg Overall Stress", f"{df['overall_stress'].mean():.1f} / 5")
    c5.metric("Walk to Campus",     f"{(df['transport_mode'] == 'Walking').mean()*100:.0f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Research Question")
        st.info(
            "Do commuting patterns significantly affect the academic performance "
            "and well-being of students at Siam University?"
        )
        st.markdown("""
        **This project investigates:**
        - How students travel: mode, time, cost, and distance
        - How commuting relates to GPA, stress, lateness, and missed classes
        - Which commuting factors most strongly predict academic performance
        """)

    with col2:
        daily = (
            df.groupby("response_date")
            .size()
            .reset_index(name="Daily Responses")
        )
        daily["Cumulative"] = daily["Daily Responses"].cumsum()
        fig = px.area(
            daily, x="response_date", y="Cumulative",
            title="Survey Response Timeline",
            labels={"response_date": "Date", "Cumulative": "Total Responses"},
        )
        fig.add_hline(
            y=125, line_dash="dash", line_color="green",
            annotation_text="Target: 125",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Dataset at a Glance")

    col3, col4, col5 = st.columns(3)

    with col3:
        walk_pct = (df["transport_mode"] == "Walking").mean() * 100
        fig = px.pie(
            values=[walk_pct, 100 - walk_pct],
            names=["Walking", "Other modes"],
            title="Transport Mode: Walking vs Other",
            hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        gpa_df = df[df["gpa"] > 0]
        fig = px.histogram(
            gpa_df, x="gpa", nbins=16,
            title="GPA Distribution (Freshers Excluded)",
            labels={"gpa": "GPA"},
        )
        fig.update_layout(bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

    with col5:
        stress_counts = df["overall_stress"].value_counts().sort_index().reset_index()
        stress_counts.columns = ["Stress Level", "Count"]
        stress_counts["Stress Level"] = stress_counts["Stress Level"].map(STRESS_LABELS)
        fig = px.bar(
            stress_counts, x="Stress Level", y="Count", text="Count",
            title="Overall Semester Stress Distribution",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


# ── PAGE: DEMOGRAPHICS ────────────────────────────────────────────────────────

def page_demographics(df: pd.DataFrame) -> None:
    st.title("Demographics")
    st.caption(f"n = {len(df)} respondents")

    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("International Students",
              f"{(df['student_type'] == 'International').mean()*100:.0f}%")
    c2.metric("Most Common Year", "2nd Year")
    c3.metric("Global Academy",
              f"{(df['faculty'] == 'Global Academy').mean()*100:.0f}%")
    c4.metric("Male Respondents",
              f"{(df['gender'] == 'Male').mean()*100:.0f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        year_counts = (
            df["year_of_study"].value_counts()
            .reindex(YEAR_ORDER).fillna(0).reset_index()
        )
        year_counts.columns = ["Year", "Count"]
        fig = px.bar(
            year_counts, x="Year", y="Count", text="Count",
            title="Year of Study Distribution", color="Year",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        gender_counts = df["gender"].value_counts().reset_index()
        gender_counts.columns = ["Gender", "Count"]
        fig = px.pie(
            gender_counts, names="Gender", values="Count",
            title="Gender Distribution", hole=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fac_counts = df["faculty"].value_counts().reset_index()
        fac_counts.columns = ["Faculty", "Count"]
        fig = px.pie(
            fac_counts, names="Faculty", values="Count",
            title="Faculty Distribution", hole=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.histogram(
            df, x="year_of_study", color="student_type",
            barmode="stack",
            title="Student Type by Year of Study",
            category_orders={"year_of_study": YEAR_ORDER},
            labels={"year_of_study": "Year of Study", "student_type": "Student Type"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col5, col6 = st.columns(2)

    with col5:
        budget_counts = (
            df["monthly_budget_thb"].value_counts()
            .reindex(BUDGET_ORDER).fillna(0).reset_index()
        )
        budget_counts.columns = ["Budget (THB)", "Count"]
        fig = px.bar(
            budget_counts, x="Budget (THB)", y="Count", text="Count",
            title="Monthly Living Budget (THB), Excl. Rent and Utilities",
            color="Budget (THB)",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        hour_counts = (
            df["departure_hour"].dropna().astype(int)
            .value_counts().sort_index().reset_index()
        )
        hour_counts.columns = ["Hour", "Count"]
        hour_counts["Time Label"] = hour_counts["Hour"].apply(lambda h: f"{h:02d}:00")
        fig = px.bar(
            hour_counts, x="Time Label", y="Count", text="Count",
            title="Departure Time Distribution (Hour of Day)",
            labels={"Time Label": "Departure Hour", "Count": "Students"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Monthly Budget by Student Type")
    fig = px.box(
        df, x="student_type", y="monthly_budget_num",
        color="student_type",
        title="Monthly Budget Distribution by Student Type",
        labels={
            "student_type": "Student Type",
            "monthly_budget_num": "Monthly Budget (THB)",
        },
        points="all",
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


# ── PAGE: COMMUTING INSIGHTS ──────────────────────────────────────────────────

def page_commuting(df: pd.DataFrame) -> None:
    st.title("Commuting Insights")
    st.caption(f"n = {len(df)} respondents")

    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Median Commute",   f"{int(df['commute_time_mins'].median())} min", "one-way")
    c2.metric("Walk to Campus",   f"{(df['transport_mode'] == 'Walking').mean()*100:.0f}%")
    c3.metric("Live Within 5 km", f"{(df['distance_from_campus'] == '0-5km').mean()*100:.0f}%")
    c4.metric("Median Daily Cost",f"{int(df['daily_transport_cost_thb'].median())} THB")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        mode_counts = df["transport_mode"].value_counts().reset_index()
        mode_counts.columns = ["Mode", "Count"]
        fig = px.bar(
            mode_counts, x="Count", y="Mode", orientation="h",
            title="Primary Transport Mode", color="Mode", text="Count",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        dist_order = ["0-5km", "6-10km", "11-15km", "16-20km", "More than 20km"]
        dist_counts = (
            df["distance_from_campus"].value_counts()
            .reindex(dist_order).fillna(0).reset_index()
        )
        dist_counts.columns = ["Distance", "Count"]
        fig = px.bar(
            dist_counts, x="Distance", y="Count", text="Count",
            title="Distance from Campus", color="Distance",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col3, col4 = st.columns(2)

    with col3:
        fig = px.box(
            df, x="transport_mode", y="commute_time_mins",
            title="Commute Time by Transport Mode",
            labels={"transport_mode": "Transport Mode", "commute_time_mins": "Commute Time (min)"},
            color="transport_mode", points="all",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.box(
            df, x="transport_mode", y="daily_transport_cost_thb",
            title="Daily Transport Cost by Mode",
            labels={"transport_mode": "Transport Mode", "daily_transport_cost_thb": "Daily Cost (THB)"},
            color="transport_mode", points="all",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col5, col6 = st.columns(2)

    with col5:
        fig = px.scatter(
            df, x="distance_km", y="commute_time_mins",
            color="transport_mode", trendline="ols",
            title="Commute Time vs. Distance from Campus",
            labels={
                "distance_km": "Distance from Campus (km)",
                "commute_time_mins": "Commute Time (min)",
                "transport_mode": "Transport Mode",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        fig = px.box(
            df, x="transport_mode", y="commute_stress",
            title="Commute Stress Level by Transport Mode",
            labels={"transport_mode": "Transport Mode", "commute_stress": "Commute Stress (1-5)"},
            color="transport_mode", points="all",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col7, col8 = st.columns(2)

    with col7:
        bracket_counts = df["commute_bracket"].value_counts().reset_index()
        bracket_counts.columns = ["Commute Bracket", "Count"]
        fig = px.pie(
            bracket_counts, names="Commute Bracket", values="Count",
            title="Commute Time Bracket Distribution", hole=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col8:
        transfer_counts = (
            df["num_transfers"].value_counts().sort_index().reset_index()
        )
        transfer_counts.columns = ["Transfers", "Count"]
        transfer_counts["Transfers"] = transfer_counts["Transfers"].map(
            {0: "0", 1: "1", 2: "2", 3: "3", 4: "More than 4"}
        )
        fig = px.bar(
            transfer_counts, x="Transfers", y="Count", text="Count",
            title="Number of Transfers During Commute",
            labels={"Transfers": "Number of Transfers", "Count": "Students"},
            color="Transfers",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


# ── PAGE: ACADEMIC IMPACT ─────────────────────────────────────────────────────

def page_academic(df: pd.DataFrame) -> None:
    st.title("Academic Impact")
    st.caption(f"n = {len(df)} total respondents")

    df_gpa = df[df["gpa"] > 0].copy()
    df_gpa["Stress Level"]   = df_gpa["overall_stress"].map(STRESS_LABELS)
    df_gpa["Times Late"]     = df_gpa["late_due_to_commute"].map(LATE_LABELS)
    df_gpa["Classes Missed"] = df_gpa["missed_classes_commute"].map(MISSED_LABELS)

    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean GPA",                f"{df_gpa['gpa'].mean():.2f}", "excl. freshers")
    c2.metric("High Stress (4-5)",        f"{(df['overall_stress'] >= 4).mean()*100:.0f}%", "of respondents")
    c3.metric("Late ≥ 1× / Month",        f"{(df['late_due_to_commute'] > 0).mean()*100:.0f}%", "due to commute")
    c4.metric("Freshers (GPA = 0)",       f"{(df['gpa'] == 0).sum()} students", "excluded from GPA charts")

    st.divider()
    st.subheader("GPA Distribution and Stress")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df_gpa, x="Stress Level", y="gpa", color="Stress Level",
            title="GPA by Overall Semester Stress Level",
            category_orders={"Stress Level": list(STRESS_LABELS.values())},
            points="all", labels={"gpa": "GPA"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        gpa_bracket = (
            df_gpa.groupby("commute_bracket", observed=True)["gpa"]
            .agg(["mean", "median", "count"]).reset_index()
        )
        gpa_bracket.columns = ["Commute Time", "Average GPA", "Median GPA", "Count"]
        fig = px.bar(
            gpa_bracket, x="Commute Time", y="Average GPA",
            text_auto=".2f",
            title="Average GPA by Commute Time Bracket",
            color="Commute Time",
            hover_data={"Median GPA": ":.2f", "Count": True},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Attendance and Punctuality")

    col3, col4 = st.columns(2)

    with col3:
        fig = px.box(
            df_gpa, x="Times Late", y="gpa", color="Times Late",
            title="GPA by Monthly Lateness Due to Commute",
            category_orders={"Times Late": list(LATE_LABELS.values())},
            points="all", labels={"gpa": "GPA"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.box(
            df_gpa, x="Classes Missed", y="gpa", color="Classes Missed",
            title="GPA by Monthly Missed Classes Due to Commute",
            category_orders={"Classes Missed": list(MISSED_LABELS.values())},
            points="all", labels={"gpa": "GPA"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Study Habits and Commute Interaction")

    col5, col6 = st.columns(2)

    with col5:
        fig = px.scatter(
            df_gpa, x="daily_study_hours", y="gpa",
            color="commute_bracket", trendline="ols",
            title="GPA vs. Daily Study Hours (by Commute Bracket)",
            labels={
                "daily_study_hours": "Study Hours per Day",
                "gpa": "GPA",
                "commute_bracket": "Commute Time",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        fig = px.scatter(
            df_gpa, x="commute_time_mins", y="gpa",
            color="overall_stress", trendline="ols",
            title="GPA vs. Commute Time (coloured by Stress Level)",
            labels={
                "commute_time_mins": "Commute Time (min)",
                "gpa": "GPA",
                "overall_stress": "Overall Stress",
            },
            color_continuous_scale="RdYlGn_r",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Study Patterns and Academic Satisfaction")

    col7, col8 = st.columns(2)

    with col7:
        sp_counts = df["study_pattern"].value_counts().reset_index()
        sp_counts.columns = ["Study Pattern", "Count"]
        fig = px.pie(
            sp_counts, names="Study Pattern", values="Count",
            title="Study Patterns of Respondents", hole=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col8:
        study_gpa = (
            df_gpa.groupby("study_pattern")["gpa"]
            .mean().reset_index().sort_values("gpa", ascending=False)
        )
        study_gpa.columns = ["Study Pattern", "Average GPA"]
        fig = px.bar(
            study_gpa, x="Average GPA", y="Study Pattern", orientation="h",
            text_auto=".2f",
            title="Average GPA by Study Pattern",
            color="Average GPA", color_continuous_scale="Blues",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Academic Satisfaction by Commute Stress")

    satisfaction_stress = (
        df.groupby("commute_stress")["academic_satisfaction"]
        .mean().reset_index()
    )
    satisfaction_stress.columns = ["Commute Stress", "Average Academic Satisfaction"]
    satisfaction_stress["Commute Stress"] = satisfaction_stress["Commute Stress"].map(STRESS_LABELS)
    fig = px.line(
        satisfaction_stress, x="Commute Stress", y="Average Academic Satisfaction",
        markers=True,
        title="Academic Satisfaction vs. Commute Stress Level",
        labels={
            "Commute Stress": "Commute Stress Level",
            "Average Academic Satisfaction": "Average Satisfaction (1-5)",
        },
    )
    fig.update_traces(line=dict(width=2), marker=dict(size=8))
    st.plotly_chart(fig, use_container_width=True)


# ── PAGE: CORRELATION ANALYSIS ────────────────────────────────────────────────

def page_correlation(df: pd.DataFrame) -> None:
    st.title("Correlation Analysis")

    st.divider()
    st.subheader("Pearson Correlation Heatmap")
    st.markdown(
        "Pearson correlation (r) measures the linear relationship between two variables. "
        "Values range from −1 (perfect negative) to +1 (perfect positive). "
        "Values near 0 indicate little to no linear relationship."
    )

    # .corr() computes Pearson r for every pair of columns → 12×12 matrix
    # RdBu_r: red = strong positive, blue = strong negative, white = near zero
    corr_labeled = df[CORR_COLS].rename(columns=FEATURE_LABELS)
    corr_matrix  = corr_labeled.corr().round(2)
    fig = px.imshow(
        corr_matrix, text_auto=True, aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Correlation Matrix: Commuting and Academic Factors",
    )
    fig.update_layout(height=560)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Key Correlation Findings")

    # Compute the four most informative pairwise correlations from the data
    r_cs_os   = round(df["commute_stress"].corr(df["overall_stress"]), 2)
    r_tf_cs   = round(df["travel_fatigue_impact"].corr(df["commute_stress"]), 2)
    r_late_ms = round(df["late_due_to_commute"].corr(df["missed_classes_commute"]), 2)
    df_gpa    = df[df["gpa"] > 0]   # exclude freshers for GPA-related correlations
    r_gpa_sat = round(df_gpa["gpa"].corr(df_gpa["academic_satisfaction"]), 2)

    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)

    c1.info(
        f"**Commute Stress ↔ Overall Stress**\n\n"
        f"r = {r_cs_os} — Moderate positive relationship.\n\n"
        "Students with stressful commutes tend to report higher overall semester stress."
    )
    c2.warning(
        f"**Travel Fatigue ↔ Commute Stress**\n\n"
        f"r = {r_tf_cs} — Moderate positive relationship.\n\n"
        "Higher commute stress is associated with greater fatigue impact on lectures."
    )
    c3.error(
        f"**Times Late ↔ Missed Classes**\n\n"
        f"r = {r_late_ms} — Strong positive relationship.\n\n"
        "Students who are frequently late are substantially more likely to miss class entirely."
    )
    c4.success(
        f"**GPA ↔ Academic Satisfaction**\n\n"
        f"r = {r_gpa_sat} — Positive relationship.\n\n"
        "Students with higher GPAs tend to report greater satisfaction with their performance."
    )

    st.divider()
    st.subheader("GPA Correlations: What Matters Most?")
    st.markdown(
        "The chart below ranks every factor by its Pearson correlation with GPA "
        "(students with GPA > 0 only)."
    )

    # Extract only the GPA column from the correlation matrix, drop GPA-vs-GPA row (always 1.0)
    # sort_values() puts the most negative at top — chart reads weakest → strongest
    gpa_corrs = (
        df_gpa[CORR_COLS].corr()["gpa"]
        .drop("gpa")
        .rename(index=FEATURE_LABELS)
        .sort_values()
        .reset_index()
    )
    gpa_corrs.columns = ["Factor", "Correlation with GPA"]
    fig = px.bar(
        gpa_corrs, x="Correlation with GPA", y="Factor", orientation="h",
        title="Pearson Correlation of Each Factor with GPA",
        color="Correlation with GPA",
        color_continuous_scale="RdBu", range_color=[-1, 1],
    )
    fig.add_vline(x=0, line_dash="dash", line_color="grey")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Key Scatter Relationships")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            df_gpa, x="overall_stress", y="gpa", trendline="ols",
            title="GPA vs. Overall Stress",
            labels={"overall_stress": "Overall Stress (1-5)", "gpa": "GPA"},
            color_discrete_sequence=["steelblue"],
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(
            df_gpa, x="daily_study_hours", y="gpa", trendline="ols",
            title="GPA vs. Daily Study Hours",
            labels={"daily_study_hours": "Study Hours per Day", "gpa": "GPA"},
            color_discrete_sequence=["seagreen"],
        )
        st.plotly_chart(fig, use_container_width=True)


# ── PAGE: MODELING ────────────────────────────────────────────────────────────

def page_modeling(df: pd.DataFrame) -> None:
    st.title("Predictive Modeling")
    st.markdown(
        "Two regression models were trained to predict GPA from commuting and "
        "stress-related features. Both use the same 11 features, the same "
        "Min-Max normalization, and the same 80/20 train-test split (random seed 42) "
        "so their results are directly comparable."
    )

    # Run both models (results are cached — only computed once per session)
    lr_r2, lr_mae, lr_coef,       lr_results            = run_regression(df)
    dt_r2, dt_mae, dt_importance, dt_results, dt_model  = run_decision_tree(df)

    # Section 1: Model Comparison
    st.divider()
    st.subheader("Model Comparison")

    comp_df = pd.DataFrame({
        "Model": ["Multiple Linear Regression", "Decision Tree Regressor"],
        "R² Score": [round(lr_r2, 3), round(dt_r2, 3)],
        "Mean Absolute Error": [round(lr_mae, 3), round(dt_mae, 3)],
        "Train-Test Split": ["80 / 20", "80 / 20"],
        "Max Depth": ["N/A", "3 (min 10 samples/leaf)"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown(
        "**R²** — proportion of GPA variance the model explains (higher is better).  \n"
        "**MAE** — average GPA prediction error in GPA points (lower is better)."
    )

    # Section 2: Multiple Linear Regression
    st.divider()
    st.subheader("Model 1 — Multiple Linear Regression")
    st.markdown(
        "A Multiple Linear Regression model trained to examine which commuting and "
        "stress factors most influence GPA. All features are Min-Max normalized before fitting. "
        "Students with GPA = 0 (freshers) are excluded."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score",            f"{lr_r2:.3f}", help="Proportion of GPA variance explained")
    c2.metric("Mean Absolute Error",  f"{lr_mae:.3f}", help="Average GPA prediction error")
    c3.metric("Data Split",           "80% train / 20% test")

    col_a, col_b = st.columns(2)

    with col_a:
        fig = px.bar(
            lr_coef, x="Coefficient", y="Feature", orientation="h",
            title="Feature Coefficients: Effect Direction on GPA",
            color="Coefficient",
            color_continuous_scale="RdBu",
            labels={"Coefficient": "Coefficient Value", "Feature": ""},
        )
        fig.add_vline(x=0, line_dash="dash", line_color="grey")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig = px.scatter(
            lr_results, x="Actual GPA", y="Predicted GPA",
            title="Linear Regression — Actual vs. Predicted GPA (Test Set)",
            trendline="ols",
        )
        fig.add_shape(
            type="line", x0=2.5, y0=2.5, x1=4.0, y1=4.0,
            line=dict(dash="dash", color="grey"),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "A **positive coefficient** means higher values of that feature are associated with a "
        "higher GPA. A **negative coefficient** means the opposite. The R² score tells us how "
        "much of the GPA variation the model explains using commuting factors alone."
    )

    # Section 3: Decision Tree Regressor
    st.divider()
    st.subheader("Model 2 — Decision Tree Regressor")
    st.markdown(
        "A Decision Tree Regressor trained on the same features and data split. "
        "The tree is limited to a maximum depth of 3 with a minimum of 10 samples "
        "per leaf to prevent overfitting on this dataset."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score",            f"{dt_r2:.3f}", help="Proportion of GPA variance explained")
    c2.metric("Mean Absolute Error",  f"{dt_mae:.3f}", help="Average GPA prediction error")
    c3.metric("Max Tree Depth",       "3")

    col_c, col_d = st.columns(2)

    with col_c:
        fig = px.bar(
            dt_importance, x="Importance", y="Feature", orientation="h",
            title="Feature Importance: Decision Tree",
            color="Importance",
            color_continuous_scale="Blues",
            labels={"Importance": "Importance Score", "Feature": ""},
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        fig = px.scatter(
            dt_results, x="Actual GPA", y="Predicted GPA",
            title="Decision Tree — Actual vs. Predicted GPA (Test Set)",
            trendline="ols",
        )
        fig.add_shape(
            type="line", x0=2.5, y0=2.5, x1=4.0, y1=4.0,
            line=dict(dash="dash", color="grey"),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "**Feature importance** measures how much each feature reduces prediction error "
        "across all splits in the tree. Unlike regression coefficients, importance scores "
        "are always positive — they show *how much* each feature contributes, not the direction."
    )

    # Section 4: Decision Tree Diagram
    st.divider()
    st.subheader("Decision Tree Structure (Max Depth 3)")
    st.markdown(
        "Each node shows: the split condition, number of samples, and the mean GPA value "
        "predicted at that node. Leaf nodes (bottom) show the final GPA prediction."
    )

    feature_names = [FEATURE_LABELS[f] for f in FEATURE_COLS]
    fig_tree, ax = plt.subplots(figsize=(20, 8))
    plot_tree(
        dt_model,
        feature_names=feature_names,
        filled=True,       # colour nodes by predicted GPA value (darker = higher)
        rounded=True,      # rounded box corners for readability
        fontsize=8,
        ax=ax,
        impurity=False,    # hide MSE values to keep nodes clean
        precision=2,       # show split thresholds to 2 decimal places
    )
    fig_tree.tight_layout()
    st.pyplot(fig_tree)
    plt.close(fig_tree)  # free memory after rendering

    st.caption(
        "Note: Academic performance is shaped by many factors beyond commuting. "
        "Both models capture the commuting-related contribution only — not the full picture."
    )


# ── APP ENTRY POINT ───────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Commute & Academic Performance",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load data — requires commute_cleaned.xlsx to exist in the same folder
try:
    df = load_data()
except FileNotFoundError:
    st.error(
        f"Clean dataset not found: `{CLEAN_FILE}`\n\n"
        "Please place `commute_cleaned.xlsx` in the same folder as this script, "
        "or run `data_cleaning.py` first to generate it."
    )
    st.stop()

with st.sidebar:
    st.markdown("## Commute & Academic Performance")
    st.markdown("**Does Your Commute Affect Your Grades?**")
    st.markdown(f"**Respondents:** {len(df)} students")
    st.divider()
    page = st.radio("Navigate to", [
        "Overview",
        "Demographics",
        "Commuting Insights",
        "Academic Impact",
        "Correlation Analysis",
        "Modeling",
    ])
    st.divider()
    st.caption("Thu Ya Aung  ·  Siam University  ·  2026")

if   page == "Overview":            page_overview(df)
elif page == "Demographics":        page_demographics(df)
elif page == "Commuting Insights":  page_commuting(df)
elif page == "Academic Impact":     page_academic(df)
elif page == "Correlation Analysis":page_correlation(df)
elif page == "Modeling":            page_modeling(df)
