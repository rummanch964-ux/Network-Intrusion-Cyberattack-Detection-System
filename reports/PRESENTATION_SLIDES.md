# Presentation Slides Outline
## AI-Based Network Intrusion Detection & Cyberattack Classification System

---

### Slide 1: Title Slide
- **Title**: AI-Based Network Intrusion Detection & Cyberattack Classification System
- **Subtitle**: Machine Learning Semester Project (Cybersecurity + ML)
- **Dataset**: **CIC-DDoS2019** | **Algorithms**: Decision Tree, Random Forest, SVM, XGBoost | **UI**: Streamlit Dashboard

---

### Slide 2: Motivation & Problem Statement
- High-rate DDoS floods (DNS/NTP/LDAP/MSSQL/SNMP/SSDP/TFTP/UDP reflection + TCP SYN floods) can take down university or enterprise servers in seconds.
- Manual traffic inspection is impossible at scale.
- **Goal**: Automatically classify network flows as **Normal** vs. **Attack**, identify the **specific DDoS attack type**, and alert administrators.

---

### Slide 3: Dataset Overview — CIC-DDoS2019
- **Source**: Canadian Institute for Cybersecurity (UNB) — 15C curated split.
- **Raw size**: 600,000 flows × 14 CICFlowMeter network-flow features.
- **Leakage-free cleaning**: Removed 390,665 exact duplicate flood flows *before* splitting → **209,335 unique flows**.
- **12 Classes**: `Normal` + 11 DDoS attacks (`DrDoS_DNS`, `DrDoS_LDAP`, `DrDoS_MSSQL`, `DrDoS_NetBIOS`, `DrDoS_NTP`, `DrDoS_SNMP`, `DrDoS_SSDP`, `DrDoS_UDP`, `Syn`, `TFTP`, `UDP-lag`).
- *Visual*: Insert `reports/figures/eda_category_distribution.png` & `eda_binary_distribution.png`.

---

### Slide 4: Preprocessing & Feature Selection
- **Stratified 80/20 split**: **167,468 train** / **41,867 test** unique flows.
- **Feature selection** (training split only): Dropped 1 collinear feature (`act_data_pkt_fwd`) → **13 features kept**.
- **Class weighting**: Square-root balanced sample weights to boost recall on smaller classes (`DrDoS_NetBIOS`, `DrDoS_LDAP`).

---

### Slide 5: Four ML Algorithms Compared
| Algorithm | Core Mechanism | Notes |
|---|---|---|
| **Decision Tree** | Rule-based recursive splitting | Fast, interpretable baseline |
| **Random Forest** | 150 trees with majority voting | Ensemble variance reduction |
| **SVM (RBF)** | Margin-maximizing hyperplane | Quantile-scaled; 30k stratified subsample |
| **XGBoost** | Sequential gradient-boosted trees | Best accuracy & F1 on both tasks |

---

### Slide 6: Binary Classification Results (Normal vs. Attack)
| Model | Accuracy | Precision | Recall | F1-Score | Train (s) |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 99.95% | 99.97% | 99.96% | 99.97% | 0.53 |
| Random Forest | 99.95% | 99.97% | 99.97% | 99.97% | 7.18 |
| SVM (RBF) | 99.84% | 99.94% | 99.86% | 99.90% | 3.89 |
| **XGBoost ★** | **99.97%** | **99.99%** | **99.98%** | **99.98%** | **3.20** |

- **XGBoost ROC-AUC**: `0.999998` | **False Alarm Rate**: `0.060%`.
- *Visual*: Insert `reports/figures/comparison_binary.png` & `roc_binary.png`.

---

### Slide 7: Multiclass Classification Results (12 Categories)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 80.84% | 68.73% | 71.28% | 69.60% |
| Random Forest | 79.34% | 66.81% | 67.84% | 67.24% |
| SVM (RBF) | 81.31% | 69.59% | 70.63% | 69.00% |
| **XGBoost ★** | **83.10%** | **72.44%** | **74.50%** | **73.26%** |

- Top classes: `Normal` (99.9% F1), `DrDoS_NTP` (99.7% F1), `TFTP` (99.6% F1), `Syn` (91.5% F1).
- *Visual*: Insert `reports/figures/comparison_multiclass.png` & `cm_multiclass_xgboost.png`.

---

### Slide 8: Live Demo — Streamlit SOC Dashboard
- **Home Dashboard**: Security KPIs & CIC-DDoS2019 traffic breakdown.
- **Upload & Detect**: Upload flow CSV → instant Normal/Attack & 12-class predictions + CSV export.
- **Single Flow Inspector**: Compare all 4 models live on any held-out flow.
- **Live Monitor (Simulation)** & **Security Alerts**: Prioritized Critical/High/Medium alerts.

---

### Slide 9: Limitations & Future Work
- **Limitations**: UDP reflection sub-types share similar flow statistics when ports are omitted; zero-day attacks and live network domain shift.
- **Future Work**: Integrate live CICFlowMeter/Zeek capture, unsupervised anomaly detection, and SHAP explanations.

---

### Slide 10: Conclusion & Q&A
- End-to-end **Network Intrusion Detection & DDoS Classification System** built on **CIC-DDoS2019**.
- **XGBoost** leads all 4 algorithms (**99.98% binary F1**, **83.10% 12-class accuracy / 73.26% macro-F1**).
- Questions?
