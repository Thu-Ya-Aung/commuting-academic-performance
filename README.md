# Does Your Commute Affect Your Grades?
### Analyzing Commuting Patterns & Academic Performance Among University Students in Bangkok

**Author:** Thu Ya Aung  
**Institution:** Siam University — Global Academy  
**Year:** 2026

---

## Overview

Bangkok is one of the most congested cities in the world. This project investigates whether a student's daily commute — its length, cost, stress, and mode of transport — has a measurable impact on their academic performance and well-being.

Data was collected via a Google Forms survey distributed to students at Siam University, yielding **128 responses** covering demographics, commuting factors, and academic indicators including GPA, stress levels, and class attendance.

---

## Research Question

> Do commuting patterns significantly affect the academic performance and well-being of university students?

---

## Project Structure

```
commuting_academic_performance/
│
├── data_cleaning.py              # Streamlit app: data cleaning pipeline & documentation
├── dashboard.py                  # Streamlit app: interactive analysis dashboard
│
├── commute_academic_dataset.xlsx # Raw survey data (Google Forms export)
├── commute_cleaned.xlsx          # Cleaned dataset (output of data_cleaning.py)
│
└── README.md
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11+ | Core language |
| Streamlit | Interactive web dashboard |
| Pandas | Data manipulation & cleaning |
| Plotly Express | Interactive charts |
| Scikit-learn | Predictive modeling |
| Matplotlib | Decision tree visualization |

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Thu-Ya-Aung/commuting-academic-performance.git
cd commuting-academic-performance
```

**2. Install dependencies**
```bash
pip install streamlit pandas openpyxl plotly scikit-learn matplotlib
```

**3. Run the data cleaning app first**
```bash
streamlit run data_cleaning.py
```
This app documents all cleaning steps and lets you download the cleaned CSV. The `commute_cleaned.xlsx` is already included, so this step is optional if you just want to explore the dashboard.

**4. Launch the analysis dashboard**
```bash
streamlit run dashboard.py
```

---

## Dashboard Sections

- **Overview** — Key metrics, research questions, and survey response timeline
- **Demographics** — Year of study, gender, faculty, budget, departure time distribution
- **Commuting Insights** — Transport modes, distances, costs, stress by mode
- **Academic Impact** — GPA vs. stress, lateness, missed classes, and study patterns
- **Correlation Analysis** — Pearson correlation heatmap and ranked GPA correlations
- **Modeling** — Multiple Linear Regression and Decision Tree Regressor predicting GPA from commuting features

---

## Key Findings

- Students who reported higher commute stress also reported significantly higher overall semester stress (r ≈ 0.4+)
- Travel fatigue was moderately correlated with commute stress, suggesting long or unreliable commutes drain energy in lectures
- Lateness and missed classes were strongly correlated — students late due to commuting were far more likely to miss class entirely
- Both predictive models (Linear Regression and Decision Tree) achieved comparable performance, with academic satisfaction and study hours emerging as the strongest GPA-related features

---

## Dataset

The survey covered 23 questions across five categories:

1. **Demographics** — gender, year of study, faculty, student type, monthly budget
2. **Commute profile** — distance, transport mode, transfers, commute time, daily cost
3. **Academic performance** — GPA, academic satisfaction, lateness, missed classes
4. **Stress & well-being** — commute stress, overall stress, travel fatigue
5. **Study habits** — daily study hours, study pattern

Freshers (students with GPA = 0.0) were excluded from all GPA-related analyses as they had no exam results at the time of the survey.

---

## License

This project is open for reference and educational use.  
© 2026 Thu Ya Aung
