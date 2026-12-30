# ML-Based Fraud Detection System

- **Project ID:** P_202
- **Student:** Atharv Singh
- **College:** ABES Engineering College, Ghaziabad
- **Semester:** B.Tech Computer Engineering, Semester VII
- **Batch:** HCLTech Career Shaper - ABES_JAS26_Digital (AIML)_Batch 05

## What It Does

This project detects fraudulent payment transactions using three scikit-learn models: Random Forest, Logistic Regression, and Isolation Forest. It evaluates transactions on an 80/20 stratified split, assigns a 0-100% risk score with a four-tier action policy (Approve, Monitor, Step-Up OTP, Block), and explains the risk factors behind each alert.

*Note: All 5,000 transactions in `data/transactions.csv` are deterministically simulated (synthetic benchmark with 2.50% fraud rate and borderline legitimate overlap) rather than real customer banking records.*

## Screenshots

### Real-Time Transaction Simulator
![Real-Time Transaction Simulator](docs/screenshots/realtime_simulator.png)

### Model Evaluation Dashboard
![Model Evaluation Dashboard](docs/screenshots/model_evaluation.png)

## How to Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the CLI evaluation (automatically creates `data/transactions.csv` if missing):

```bash
python3 cli.py
```

Launch the Streamlit dashboard:

```bash
./run.sh
```

Run the automated test suite:

```bash
pytest -v
```

## Main Results (Holdout Split, n = 1,000: 975 Legit, 25 Fraud)

| Model | Type | PR-AUC | ROC-AUC | F1 | Precision | Recall | Specificity | Accuracy | 5-Fold CV F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest (Best) | Supervised | 0.9378 | 0.9982 | 0.8679 | 0.8214 | 0.9200 | 0.9949 | 0.9930 | 0.7773 +/- 0.0505 |
| Logistic Regression | Supervised | 0.7226 | 0.9908 | 0.6111 | 0.4681 | 0.8800 | 0.9744 | 0.9720 | 0.6263 +/- 0.0556 |
| Isolation Forest | Unsupervised | 0.5411 | 0.9824 | 0.3830 | 0.4091 | 0.3600 | 0.9867 | 0.9710 | N/A |

All 6 automated tests in `tests/test_fraud.py` pass (`6 passed`).

## Limits

- Trained on synthetic transaction data rather than real card-network logs.
- Velocity features (`tx_count_last_1h`) are pre-computed columns rather than live streaming windows.
- Risk explanations use fixed domain rules instead of model-exact SHAP attributions.

## Folder Structure

```text
ml-fraud-detection/
├── app.py                  # Streamlit 4-tab dashboard
├── cli.py                  # CLI training, evaluation, and sample scoring
├── run.sh                  # Local launcher script
├── pyproject.toml          # Project and pytest configuration
├── requirements.txt        # Python dependencies
├── data/
│   └── transactions.csv    # Simulated 5,000-row dataset (125 fraud)
├── docs/
│   ├── ML_Fraud_Detection_Project_Report.pdf  # Project report (public copy)
│   └── screenshots/                           # Real dashboard screenshots
├── src/
│   └── fraud/
│       ├── __init__.py     # Package exports
│       ├── config.py       # Feature lists, thresholds, shared scenarios
│       ├── dataset.py      # Deterministic transaction generator
│       ├── engine.py       # Preprocessing, 3 models, scoring, explanations
│       └── reporting.py    # CSV and HTML alert report exporters
└── tests/
    └── test_fraud.py       # 6 unit, evaluation, CLI, and Streamlit tests
```
