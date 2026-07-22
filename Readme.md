# 🏏 IPL Live Win Probability Prediction

An end-to-end Machine Learning project that predicts the **winning probability of the chasing team** during the second innings of an IPL match.

The model dynamically updates win probabilities based on live match situations, incorporating score, wickets, overs, required run rate, recent momentum, venue, and toss decisions.

---

## 📌 Project Overview

This project utilizes historical IPL ball-by-ball data to build a machine learning model capable of estimating the batting team's probability of winning while chasing a target.

The project covers the complete ML lifecycle:
- Data Cleaning & Preparation
- Exploratory Data Analysis (EDA)
- Feature Engineering (Momentum, Phase, and Required Rates)
- Model Training & Cross-Validation
- Performance Evaluation & Calibration
- Inference / Live Win Probability Prediction

---

## 📂 Project Structure

```
ipl-win-probability/
│
├── notebook/
│   ├── 00_data_loading.ipynb
│   ├── 01_data_preperation.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_live_prediction.ipynb
│
├── models/
│   └── xgboost_pipeline.pkl (generated after training)
│
├── processed/
│   └── features_dataset.parquet (generated during feature engineering)
│
├── .gitignore
├── Readme.md
└── requirements.txt
```

---

## 📊 Dataset & Scope

- **Scope**: Second Innings (Chasing target) of completed IPL matches.
- **Granularity**: Ball-by-ball level features.
- **Target Variable**: `batting_team_wins` (1 = Win, 0 = Loss).

### 📥 Download Datasets & Pre-trained Models
Since raw dataset files (`.csv`, `.parquet`) and trained model binary files (`.pkl`) exceed standard GitHub file size limits and are excluded via `.gitignore`, all dataset and model files are hosted on Google Drive:

📂 **[Download Datasets & Models (Google Drive Folder)](https://drive.google.com/drive/folders/1XAPxYlCwCEVrfDyOzfM6B-8I87yJZ7um?usp=sharing)**

> **Note**: After downloading, place the dataset files in the `processed/` directory and model files in the `models/` directory before running the notebooks.

---

## ⚙️ Feature Engineering Summary

The model uses 29 input features capturing state, run rate, momentum, and context:

- **Match State**: `current_score`, `wickets_lost`, `wickets_remaining`, `balls_bowled`, `balls_remaining`, `target`, `runs_required`
- **Run Rates**: `current_run_rate`, `required_run_rate`, `required_runs_per_ball`
- **Momentum & Recent Form**: `last_6_ball_runs`, `last_30_ball_runs`, `wickets_last_30_balls`, `current_over_runs`
- **Context & Categoricals**: `venue`, `city`, `batting_team`, `bowling_team`, `toss_winner`, `toss_decision`, `match_phase`, `is_powerplay`, `is_death_over`, `over`, `ball`, `batsman_runs`, `extras`, `total_runs`, `is_wicket`

---

## 🤖 Model Performance

Three gradient boosting models were benchmarked during evaluation:

| Model | Accuracy | ROC-AUC | PR-AUC | Log Loss |
|:---|:---:|:---:|:---:|:---:|
| **XGBoost (Pipeline)** | **79.02%** | **0.8639** | **0.8743** | **0.5137** |
| LightGBM | 77.33% | 0.8516 | - | - |
| CatBoost | 76.47% | 0.8496 | - | - |

> [!NOTE]
> The saved model `models/xgboost_pipeline.pkl` is an **`sklearn.pipeline.Pipeline`** containing preprocessors (Categorical Encoders/Transformers) and the trained XGBoost estimator.

### 📈 Model Evaluation & Dynamics Visualizations

![Model Benchmark Comparison](assets/model_comparison.png)

*Figure 1: Performance metrics comparison across candidate models showing XGBoost leading in ROC-AUC (0.8639) and overall accuracy (79.02%).*

![Live Win Probability Trajectory](assets/live_win_probability_trajectory.png)

*Figure 2: Simulated live ball-by-ball win probability trajectory showing dynamic updates during a second innings run-chase.*

---

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd "IPL Model"
   ```

2. **Set up a virtual environment (Recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Client Integration Guide: How to Use the Model

### 1. Load the Model Pipeline

The model is saved as a single binary file (`xgboost_pipeline.pkl`) containing both feature scaling/encoding transformers and the classifier. 

```python
import joblib
import pandas as pd

# Load pipeline (Ensure joblib, scikit-learn, and xgboost are installed)
model_path = "models/xgboost_pipeline.pkl"
model = joblib.load(model_path)
```

### 2. Prepare Input Data DataFrame

Create a single-row (or multi-row) pandas `DataFrame` matching all required schema fields:

```python
import pandas as pd

# Sample match state input (Chasing team: Royal Challengers Bengaluru vs Kolkata Knight Riders)
sample_match_state = pd.DataFrame([{
    'venue': 'M Chinnaswamy Stadium, Bengaluru',
    'city': 'Bengaluru',
    'toss_winner': 'Royal Challengers Bengaluru',
    'toss_decision': 'field',
    'batting_team': 'Royal Challengers Bengaluru',
    'bowling_team': 'Kolkata Knight Riders',
    'match_phase': 'Powerplay',
    'over': 5,
    'ball': 4,
    'batsman_runs': 4,
    'extras': 0,
    'total_runs': 4,
    'is_wicket': 0,
    'current_score': 48,
    'wickets_lost': 1,
    'balls_bowled': 34,
    'balls_remaining': 86,
    'target': 185,
    'runs_required': 137,
    'current_run_rate': 8.47,
    'required_run_rate': 9.56,
    'last_6_ball_runs': 10,
    'last_30_ball_runs': 42,
    'wickets_last_30_balls': 1,
    'wickets_remaining': 9,
    'required_runs_per_ball': 1.593,
    'current_over_runs': 8,
    'is_powerplay': 1,
    'is_death_over': 0
}])
```

### 3. Generate Win Probabilities

Use `predict_proba` to calculate percentage win probabilities for the chasing (`batting_team`) and defending (`bowling_team`) teams:

```python
# Predict win probabilities: [Probability of Loss (0), Probability of Win (1)]
probabilities = model.predict_proba(sample_match_state)[0]

win_prob = probabilities[1] * 100
loss_prob = probabilities[0] * 100

print(f"🏏 Chasing Team ({sample_match_state['batting_team'].iloc[0]}) Win Probability: {win_prob:.2f}%")
print(f"🛡️ Bowling Team ({sample_match_state['bowling_team'].iloc[0]}) Win Probability: {loss_prob:.2f}%")
```

---

## 📋 Required Schema Reference

| Column Name | Type | Description | Example |
|:---|:---|:---|:---|
| `venue` | `str` | Full stadium name | `'M Chinnaswamy Stadium, Bengaluru'` |
| `city` | `str` | Host city | `'Bengaluru'` |
| `toss_winner` | `str` | Team winning the toss | `'Royal Challengers Bengaluru'` |
| `toss_decision` | `str` | `'field'` or `'bat'` | `'field'` |
| `batting_team` | `str` | Second innings batting team | `'Royal Challengers Bengaluru'` |
| `bowling_team` | `str` | Second innings bowling team | `'Kolkata Knight Riders'` |
| `match_phase` | `str` | `'Powerplay'`, `'Middle'`, or `'Death'` | `'Powerplay'` |
| `over` | `int` | Current over number (1-20) | `5` |
| `ball` | `int` | Ball within over (1-6) | `4` |
| `batsman_runs` | `int` | Runs scored off bat on current ball | `4` |
| `extras` | `int` | Extras on current ball | `0` |
| `total_runs` | `int` | Total runs scored on current ball | `4` |
| `is_wicket` | `int` | Wicket fell on current ball (1/0) | `0` |
| `current_score` | `int` | Cumulative score in 2nd innings | `48` |
| `wickets_lost` | `int` | Cumulative wickets lost (0-10) | `1` |
| `balls_bowled` | `int` | Total legal balls bowled | `34` |
| `balls_remaining` | `int` | Total legal balls left in innings | `86` |
| `target` | `int` | Target score to win | `185` |
| `runs_required` | `int` | Runs remaining to reach target | `137` |
| `current_run_rate` | `float` | Current run rate | `8.47` |
| `required_run_rate` | `float` | Required run rate | `9.56` |
| `last_6_ball_runs` | `int` | Runs scored in preceding 6 balls | `10` |
| `last_30_ball_runs` | `int` | Runs scored in preceding 30 balls | `42` |
| `wickets_last_30_balls` | `int` | Wickets fallen in preceding 30 balls | `1` |
| `wickets_remaining` | `int` | `10 - wickets_lost` | `9` |
| `required_runs_per_ball` | `float` | `runs_required / balls_remaining` | `1.593` |
| `current_over_runs` | `int` | Runs scored so far in active over | `8` |
| `is_powerplay` | `int` | Overs 1-6 flag (1/0) | `1` |
| `is_death_over` | `int` | Overs 16-20 flag (1/0) | `0` |

---

## ⚠️ Important Usage Notes & Limitations

- **Pipeline Encapsulation**: Pass raw dataframe columns directly. The loaded `xgboost_pipeline.pkl` handles preprocessing internally.
- **Second Innings Only**: The model is strictly trained for chasing situations in completed IPL matches.
- **Inputs Missing Info**: Ensure calculated fields (`runs_required`, `balls_remaining`, `required_run_rate`) are derived accurately before inference.

---

## 📄 License

This repository is maintained for educational and portfolio demonstration purposes.