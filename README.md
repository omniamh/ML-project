# Student Stress Factors Analysis & Classification

An end-to-end exploratory data analysis (EDA) and machine learning classification project investigating psychological, physiological, environmental, academic, and social factors associated with student stress levels (`0`: Low, `1`: Medium, `2`: High).

## Overview
- **Dataset:** `StressLevelDataset.csv` (**1,100** records, **20** numeric features across 5 domains, plus `stress_level` target).
- **Objective:** Identify key stress drivers and protective factors, and evaluate multi-class classification models to predict student stress levels.
- **Notebook:** [`ML project.ipynb`](https://notebooks.githubusercontent.com/view/ipynb?browser=unknown_browser&bypass_fastly=true&color_mode=auto&commit=356315ef93eb18b6a6f6473b557eaa2438b473a4&device=unknown_device&docs_host=https%3A%2F%2Fdocs.github.com&enc_url=68747470733a2f2f7261772e67697468756275736572636f6e74656e742e636f6d2f6f6d6e69616d682f4d4c2d70726f6a6563742f333536333135656639336562313862366136663634373362353537656161323433386234373361342f4d4c25323070726f6a6563742e6970796e62&link_underline_enabled=true&logged_in=true&nwo=omniamh%2FML-project&path=ML+project.ipynb&platform=unknown_platform&repository_id=1145883769&repository_type=Repository&version=0#08acba94-bb41-4ed7-9623-cda229144f51) (also outputs `Cleaned_data.csv`).

## Feature Categories (20 Features)
- **Psychological:** `anxiety_level`, `self_esteem`, `mental_health_history`, `depression`
- **Physiological:** `headache`, `blood_pressure`, `sleep_quality`, `breathing_problem`
- **Environmental:** `noise_level`, `living_conditions`, `safety`, `basic_needs`
- **Academic:** `academic_performance`, `study_load`, `teacher_student_relationship`, `future_career_concerns`
- **Social:** `social_support`, `peer_pressure`, `extracurricular_activities`, `bullying`

## Methodology
1. **Data Cleaning & Outlier Treatment:** Checked for missing values (`0`) and duplicate rows (`0`), detected outliers using the `1.5 * IQR` rule (`noise_level`, `living_conditions`, `study_load`), replaced them with column medians, and exported `Cleaned_data.csv`.
2. **Exploratory Data Analysis & Feature Selection:** Examined correlations with `stress_level`, ANOVA F-scores (`f_classif`), Random Forest feature importance (`11` features reach ~`79%–80%` cumulative importance), bivariate/multivariate relationships (`blood_pressure`, `sleep_quality`, `self_esteem`, `social_support` vs. `anxiety_level`), class balance, and 2D `PCA`.
3. **Preprocessing & Modeling:** Split data (`80/20`, `random_state=42`) and applied `StandardScaler` for distance/margin/linear models (`KNN`, `SVM`, `Logistic Regression`), while evaluating `Decision Tree` and `Random Forest` on the unscaled split.

## Model Performance (Test Set — 220 Samples)

| Model | Test Accuracy | Notes |
| :--- | :---: | :--- |
| **KNN (`n_neighbors=7`)** | **0.900** | Best overall accuracy; trained on scaled features |
| **Decision Tree** | **0.891** | Strong interpretable baseline (`gini`) |
| **Logistic Regression** | **0.886** | Linear baseline (`max_iter=2000`) on scaled features |
| **SVM (`rbf`)** | **0.882** | Non-linear RBF kernel on scaled features |
| **Random Forest** | **0.877** | `n_estimators=300`; also used for feature importance ranking |

## Key Findings
- **Risk & Protective Signals:** Physiological and mental/academic indicators—such as `blood_pressure`, `sleep_quality`, `self_esteem`, `depression`, `bullying`, `future_career_concerns`, and `academic_performance`—show strong relationships with stress levels, while higher `social_support` helps buffer stress under moderate anxiety.
- **Classification Pattern:** Most errors occur between adjacent stress classes (`0 ↔ 1` and `1 ↔ 2`), with medium stress (`1`) showing slightly more boundary overlap than low (`0`) or high (`2`) stress.

## Project Structure
```text
├── ML project.ipynb        # Full EDA, preprocessing, visualization, and modeling pipeline
├── StressLevelDataset.csv  # Raw input dataset (1,100 rows x 21 columns)
└── Cleaned_data.csv        # Cleaned dataset generated during preprocessing
