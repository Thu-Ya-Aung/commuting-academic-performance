# data_cleaning.py
# Commuting Patterns & Academic Performance — Data Cleaning & Preprocessing
#
# Author  : Thu Ya Aung
# Project : Does Your Commute Affect Your Grades?
#
# Description:
#   Streamlit app that documents the full data cleaning pipeline applied to
#   the raw Google Forms survey export. Covers column renaming, mixed-type
#   fixes, ordinal encoding, time parsing, and derived column creation.
#   Outputs a cleaned dataset ready for use in dashboard.py.
#
# Usage:
#   streamlit run data_cleaning.py
#
# Requirements:
#   commute_academic_dataset.xlsx must be in the same folder.
#   Run this script before dashboard.py.

import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Commute & Academic Performance | Data Cleaning",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data  # cache so the file is only read and cleaned once per session
def load_and_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads the raw survey file, applies all cleaning steps, returns (raw_df, clean_df)."""

    # Read the raw Google Forms Excel export
    raw = pd.read_excel("commute_academic_dataset.xlsx")
    raw.columns = raw.columns.str.strip()  # remove accidental whitespace from headers

    # ── Step 1: Column Renaming ───────────────────────────────────────────────
    # Maps each full Google Forms question sentence to a concise variable name
    rename_map = {
        "Timestamp":
            "timestamp",
        "1. What is your gender?":
            "gender",
        "2. What year of study are you currently in?":
            "year_of_study",
        "3. Which faculty do you belong to?":
            "faculty",
        "4. What is your estimated monthly living allowance/budget (in THB) outside of rent and utilities?":
            "monthly_budget_thb",
        "5. How far is your current residence from Siam University?":
            "distance_from_campus",
        "6. What is your student type?":
            "student_type",
        "7. What is your primary mode of transportation to campus? (If multiple, pick the longest)":
            "transport_mode",
        "8. How many transfers do you take while commuting to school?":
            "num_transfers",
        "9. How reliable do you consider your primary transportation mode?":
            "transport_reliability",
        "10. On average, how many minutes does your one-way commute to campus take?":
            "commute_time_mins",
        "11. On average, how much do you spend on transportation per day (in THB)?":
            "daily_transport_cost_thb",
        "12. What is your typical departure time from home to school?":
            "departure_time",
        "13. Which days do you come to school in the week?":
            "school_days",
        "14. What is your current cumulative GPA? (Please rest assure this data is completely anonymous)":
            "gpa",
        "15. How satisfied are you with your current academic performance?":
            "academic_satisfaction",
        "16. In an average month, how many times are you late to class due to your commute?":
            "late_due_to_commute",
        "17. In an average month, how many classes do you miss entirely due to commuting issues?":
            "missed_classes_commute",
        "18. On average, how many hours per day do you spend studying outside of class?":
            "daily_study_hours",
        "19. What is your study pattern?":
            "study_pattern",
        "20. How stressful do you find your daily commute?":
            "commute_stress",
        "21. Overall, how stressful do you feel during the semester?":
            "overall_stress",
        "22. Travel fatigue negatively impacts my energy levels and focus during lectures.":
            "travel_fatigue_impact",
    }
    df = raw.rename(columns=rename_map)

    # ── Step 2: Fix Mixed-Type Columns ───────────────────────────────────────
    # Google Forms exports some columns as a mix of int and string (e.g. 0 and "0")
    # .map() converts every value to a consistent ordinal integer
    transfer_map = {0: 0, "0": 0, 1: 1, "1": 1, 2: 2, "2": 2,
                    3: 3, "3": 3, "More than 4": 4}
    df["num_transfers"] = df["num_transfers"].map(transfer_map)

    late_map = {0: 0, "0": 0, "1-2": 1, "3-5": 2, "More than 5": 3}
    df["late_due_to_commute"] = df["late_due_to_commute"].map(late_map)

    missed_map = {0: 0, "0": 0, "1-2": 1, "3-5": 2, "More than 5": 3}
    df["missed_classes_commute"] = df["missed_classes_commute"].map(missed_map)

    # ── Step 3: Ordinal Encoding (Range → Numeric Midpoint) ──────────────────
    # Category ranges (e.g. "0-5km") cannot be used in math — replace with midpoint value
    distance_map = {
        "0-5km": 2.5, "6-10km": 8.0, "11-15km": 13.0,
        "16-20km": 18.0, "More than 20km": 25.0,
    }
    df["distance_km"] = df["distance_from_campus"].map(distance_map)

    budget_map = {
        "Less than 5,000": 2500, "5,000-10,000": 7500,
        "10,001-15,000": 12500, "15,001-20,000": 17500, "More than 20,001": 22500,
    }
    df["monthly_budget_num"] = df["monthly_budget_thb"].map(budget_map)

    year_map = {"1st Year": 1, "2nd Year": 2, "3rd Year": 3, "4th Year": 4}
    df["year_num"] = df["year_of_study"].map(year_map)

    # ── Step 4: Parse Departure Time ─────────────────────────────────────────
    # Convert time string (e.g. "08:30:00") to datetime, then extract just the hour
    # errors="coerce" turns any unparseable value into NaT instead of crashing
    df["departure_time_parsed"] = pd.to_datetime(
        df["departure_time"].astype(str), format="%H:%M:%S", errors="coerce"
    )
    df["departure_hour"] = df["departure_time_parsed"].dt.hour  # integer 0-23

    # ── Step 5: Derived Columns ───────────────────────────────────────────────
    # pd.cut() splits a continuous column into labeled bins (brackets)
    df["commute_bracket"] = pd.cut(
        df["commute_time_mins"],
        bins=[0, 10, 20, 40, 200],  # edges of each bracket
        labels=["0-10 min", "11-20 min", "21-40 min", "40+ min"],
    )
    df["gpa_category"] = pd.cut(
        df["gpa"],
        bins=[-0.1, 0.0, 2.0, 2.99, 3.49, 4.01],
        labels=["No GPA yet", "Below 2.0", "2.0-2.99", "3.0-3.49", "3.5-4.0"],
    )
    # Count comma-separated school days (e.g. "Mon,Wed,Fri" → 3)
    df["num_school_days"] = df["school_days"].apply(
        lambda x: len(str(x).split(",")) if pd.notna(x) else None
    )
    df["response_date"] = pd.to_datetime(df["timestamp"]).dt.date  # date only, no time

    # Keep only final columns; drop the intermediate datetime parse column
    cols = [
        "timestamp", "response_date",
        "gender", "year_of_study", "year_num", "faculty", "student_type",
        "monthly_budget_thb", "monthly_budget_num",
        "distance_from_campus", "distance_km",
        "transport_mode", "transport_reliability",
        "num_transfers", "commute_time_mins", "commute_bracket",
        "daily_transport_cost_thb", "departure_time", "departure_hour",
        "school_days", "num_school_days",
        "gpa", "gpa_category", "academic_satisfaction",
        "late_due_to_commute", "missed_classes_commute",
        "daily_study_hours", "study_pattern",
        "commute_stress", "overall_stress", "travel_fatigue_impact",
    ]
    cols = [c for c in cols if c in df.columns]
    df_clean = df[cols]

    print(f"Data cleaning complete: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")
    return raw, df_clean


# Run cleaning
raw_df, clean_df = load_and_clean()

# ── PAGE LAYOUT ───────────────────────────────────────────────────────────────

st.title("Data Cleaning & Preprocessing")
st.markdown(
    "This page documents exactly how the raw Google Forms export was cleaned, "
    "encoded, and enriched before analysis. Use the **Download** button at the "
    "bottom to export the cleaned dataset."
)

st.divider()

# Raw dataset preview
st.subheader("Raw Dataset: Original Google Forms Export")
st.dataframe(raw_df.head(5), use_container_width=True)
st.caption(
    f"Raw shape: {raw_df.shape[0]} rows × {raw_df.shape[1]} columns. "
    "Column names are the full question text from Google Forms."
)

st.divider()
st.subheader("Cleaning and Encoding Steps")

with st.expander("Step 1 — Column Renaming", expanded=True):
    rename_table = pd.DataFrame({
        "Original Column (Google Forms)": [
            "1. What is your gender?",
            "10. On average, how many minutes does your one-way commute to campus take?",
            "14. What is your current cumulative GPA?",
            "20. How stressful do you find your daily commute?",
            "22. Travel fatigue negatively impacts my energy levels...",
            "(all 23 columns renamed)",
        ],
        "Renamed To": [
            "gender", "commute_time_mins", "gpa",
            "commute_stress", "travel_fatigue_impact", "...",
        ],
    })
    st.dataframe(rename_table, use_container_width=True, hide_index=True)

with st.expander("Step 2 — Mixed-Type Columns Fixed"):
    st.markdown(
        "Three columns stored data as a mix of integers and strings due to how "
        "Google Forms exports to Excel. These were mapped to consistent ordinal integers."
    )
    mixed_table = pd.DataFrame({
        "Column": ["num_transfers", "late_due_to_commute", "missed_classes_commute"],
        "Original Values": [
            "0, 1, 2, 3, 'More than 4'",
            "0, '1-2', '3-5', 'More than 5'",
            "0, '1-2', '3-5', 'More than 5'",
        ],
        "Mapped To (Ordinal Integer)": ["0, 1, 2, 3, 4", "0, 1, 2, 3", "0, 1, 2, 3"],
    })
    st.dataframe(mixed_table, use_container_width=True, hide_index=True)

with st.expander("Step 3 — Ordinal Encoding (Range → Midpoint)"):
    st.markdown(
        "Range-based categories were converted to numeric midpoints so they can be "
        "used in statistical analysis and regression models."
    )
    enc_table = pd.DataFrame({
        "Column": ["distance_from_campus", "monthly_budget_thb", "year_of_study"],
        "Example Original Value": ["0-5km", "5,000-10,000", "2nd Year"],
        "New Numeric Column": ["distance_km = 2.5", "monthly_budget_num = 7,500", "year_num = 2"],
    })
    st.dataframe(enc_table, use_container_width=True, hide_index=True)

with st.expander("Step 4 — Departure Time Parsed"):
    st.markdown(
        "The `departure_time` column was parsed from a time string into a proper datetime. "
        "A new column `departure_hour` was extracted (e.g., **8** for 08:30) to enable "
        "analysis of morning departure patterns."
    )

with st.expander("Step 5 — Derived Columns Created"):
    derived_table = pd.DataFrame({
        "New Column": [
            "commute_bracket", "gpa_category",
            "num_school_days", "response_date",
        ],
        "Description": [
            "Commute time grouped into four brackets: 0-10, 11-20, 21-40, and 40+ min",
            "GPA grouped into ranges. GPA = 0.0 indicates freshers with no exam results yet",
            "Number of days per week the student attends campus, parsed from school_days",
            "Date of survey submission, extracted from timestamp for the response timeline",
        ],
    })
    st.dataframe(derived_table, use_container_width=True, hide_index=True)

with st.expander("Step 6 — Min-Max Normalization (Modeling Only)"):
    st.markdown(
        "Before running the regression and decision tree models, all numeric features "
        "are scaled to the range [0, 1] using Min-Max Normalization."
    )
    st.latex(r"X_{\text{scaled}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}}")
    st.markdown(
        "This ensures no single feature dominates due to a larger numeric scale "
        "(e.g., `daily_transport_cost_thb` vs. `commute_stress`). "
        "The original dataset is **not** modified — scaling is applied only during modeling."
    )

st.divider()

# Cleaned dataset preview
st.subheader("Cleaned Dataset Preview")
st.dataframe(clean_df.head(10), use_container_width=True)
st.caption(
    f"Cleaned shape: {clean_df.shape[0]} rows × {clean_df.shape[1]} columns "
    f"(original 23 + {clean_df.shape[1] - 23} derived columns)."
)

st.divider()

# Check for any remaining missing values after cleaning
st.subheader("Missing Values Check")
null_counts = clean_df.isnull().sum()
null_counts = null_counts[null_counts > 0].reset_index()
null_counts.columns = ["Column", "Missing Values"]

if null_counts.empty:
    st.success("No missing values detected in any column after cleaning.")
else:
    st.warning("The following columns still have missing values after cleaning:")
    st.dataframe(null_counts, use_container_width=True, hide_index=True)

st.divider()

# Summary statistics for key numeric columns
st.subheader("Descriptive Statistics")
numeric_cols = [
    "commute_time_mins", "daily_transport_cost_thb", "distance_km",
    "gpa", "commute_stress", "overall_stress",
    "travel_fatigue_impact", "academic_satisfaction", "daily_study_hours",
]
st.dataframe(
    clean_df[numeric_cols].describe().round(2).T.rename(columns={
        "count": "Count", "mean": "Mean", "std": "Std Dev",
        "min": "Min", "25%": "Q1", "50%": "Median", "75%": "Q3", "max": "Max",
    }),
    use_container_width=True,
)

st.divider()

# Download button — converts the cleaned DataFrame to CSV in memory, no disk write needed
st.subheader("Download Cleaned Dataset")
st.markdown(
    "Click the button below to download the cleaned dataset as a CSV file. "
    "This file is required to run the analysis dashboard (`dashboard.py`)."
)

csv_data = clean_df.to_csv(index=False).encode("utf-8")  # encode to bytes for download

st.download_button(
    label="⬇ Download commute_cleaned.csv",
    data=csv_data,
    file_name="commute_cleaned.csv",
    mime="text/csv",
)

st.caption(
    f"File contains {clean_df.shape[0]} rows × {clean_df.shape[1]} columns. "
    "Save it to the same folder as dashboard.py before running the analysis dashboard."
)
