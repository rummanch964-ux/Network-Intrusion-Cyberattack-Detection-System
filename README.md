# 🛡️ AI-Based Network Intrusion Detection & Cyberattack Classification System

A complete Machine Learning + Cybersecurity project that analyzes network traffic flows, detects suspicious/malicious activity (**Binary Classification**), identifies specific cyberattack categories (**Multiclass Classification**), compares **4 ML algorithms** scientifically, and integrates the best-performing models into an interactive **Streamlit SOC Dashboard**.

---

## 🎯 Project Objectives

1. **Analyze network traffic data** using the real-world **CIC-DDoS2019** benchmark dataset (600,000 raw flows → 209,335 unique flows after deduplication).
2. **Detect normal vs. malicious traffic** (Binary Classification) and **classify specific DDoS attack categories** (12-class Multiclass Classification): `Normal`, `DrDoS_DNS`, `DrDoS_LDAP`, `DrDoS_MSSQL`, `DrDoS_NetBIOS`, `DrDoS_NTP`, `DrDoS_SNMP`, `DrDoS_SSDP`, `DrDoS_UDP`, `Syn`, `TFTP`, and `UDP-lag`.
3. **Compare 4 ML algorithms** on the exact same train/test split:
   - **Decision Tree**
   - **Random Forest**
   - **Support Vector Machine (SVM - RBF kernel)**
   - **XGBoost**
4. **Select the best model** based on F1-score and Recall (minimizing missed attacks) and deploy it in a **web-based monitoring dashboard** with CSV upload, visual analytics, confusion matrices, and prioritized security alerts.

---

## 📁 Project Structure

```text
├── app/
│   └── dashboard.py              # Interactive Streamlit web dashboard (9 pages)
├── data/
│   ├── cicddos2019/              # CIC-DDoS2019 raw CSV files (train.csv, test.csv)
│   ├── processed/                # Held-out test sample for live simulation
│   └── sample/                   # Demo CSV files (labeled & unlabeled)
├── models/
│   ├── binary_*.joblib           # 4 trained binary classifiers
│   ├── multiclass_*.joblib       # 4 trained multiclass classifiers
│   └── metadata.json             # Selected features, class names, medians, best models
├── notebooks/
│   └── 01_eda_and_modeling.ipynb # Interactive EDA & modeling walkthrough notebook
├── reports/
│   ├── figures/                  # EDA plots, confusion matrices, ROC curves, feature importances
│   ├── metrics.json              # Complete evaluation metrics for all 8 models
│   ├── model_comparison.csv      # Summary comparison table
│   ├── FINAL_PROJECT_REPORT.md   # Full academic project report
│   └── PRESENTATION_SLIDES.md    # Ready-to-present slide deck outline
├── scripts/
│   └── download_data.py          # Automated CIC-DDoS2019 dataset downloader
├── src/
│   ├── config.py                 # Paths, attack mappings, severity, hyperparameters
│   ├── data_loader.py            # Dataset loading, cleaning, label normalization
│   ├── preprocessing.py          # Class capping, stratified splitting, feature selection
│   ├── eda.py                    # Automated EDA chart generator
│   ├── models.py                 # Decision Tree, Random Forest, SVM, XGBoost builders
│   ├── evaluation.py             # Metrics, confusion matrix, ROC, comparison plots
│   ├── predictor.py              # Inference engine used by CLI & dashboard
│   └── train.py                  # Full end-to-end training & evaluation pipeline
├── predict.py                    # Command-line CSV batch prediction tool
├── train.py                      # Training pipeline entry point
└── requirements.txt              # Python dependencies
```

---

## 🚀 Quick Start

### 1. Activate Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download the Dataset (already included if downloaded)
```powershell
python scripts/download_data.py
```

### 3. Run the Training & Evaluation Pipeline
```powershell
python train.py
```
This loads the CIC-DDoS2019 dataset (600,000 raw flows → 209,335 unique flows after deduplication), generates EDA charts, trains all 4 algorithms for both Binary and 12-class Multiclass tasks, evaluates them, and saves the models and reports.

### 4. Launch the Streamlit Dashboard
```powershell
streamlit run app/dashboard.py
```

### 5. Command-Line Prediction (Optional)
```powershell
python predict.py data/sample/sample_traffic_unlabeled.csv -o predictions.csv
```

---

## 🖥️ Dashboard Features

- **🏠 Home Dashboard**: High-level security KPIs, CIC-DDoS2019 traffic breakdown, best models, and latest scan summary.
- **📤 Upload & Detect**: Upload any CIC-DDoS2019/CICFlowMeter-format CSV (or test with the built-in labeled/unlabeled demo CSVs), choose models, inspect predictions, and download annotated CSV results.
- **📊 Traffic Analysis**: Interactive log-scale feature boxplots, 2D feature scatter plots, and top targeted destination ports.
- **🔍 Single Flow Prediction**: Inspect individual held-out network flows, tweak key features live, and compare predictions across all 4 algorithms side-by-side.
- **📡 Live Monitor (Simulation)**: Replays held-out flows in streaming batches to simulate a real-time SOC console.
- **📈 Model Comparison**: Side-by-side metrics table, grouped bar charts, radar plot, training time comparison, per-category F1-scores, ROC curves, and feature importance.
- **🧮 Confusion Matrices**: Interactive normalized/raw confusion matrices and full classification reports for every model.
- **🚨 Security Alerts**: Prioritized alert console (`Critical`, `High`, `Medium`) with filtering and CSV export.
- **ℹ️ About the Project**: Methodology, attack descriptions, limitations, and embedded EDA plots.

---

## ⚠️ Limitations & Future Work

- **Dataset-based detection**: Real-world enterprise traffic can differ from CIC-DDoS2019 lab captures; periodic retraining is required.
- **Zero-day attacks**: Supervised classifiers can struggle on completely unseen attack signatures (combining with unsupervised anomaly detection is a natural extension).
- **Real-time capture**: The live monitor replays recorded flows; true real-time deployment requires a packet/flow extractor (e.g., CICFlowMeter or Zeek) feeding this model pipeline.
