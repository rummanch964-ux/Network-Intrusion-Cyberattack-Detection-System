# AI-Based Network Intrusion Detection and Cyberattack Classification System
## Final Project Report (CIC-DDoS2019)

---

## 1. Executive Summary

Distributed Denial-of-Service (DDoS) attacks — particularly reflection/amplification floods over DNS, NTP, LDAP, MSSQL, SNMP, SSDP, NetBIOS, TFTP, and UDP, as well as TCP SYN floods — can saturate enterprise and university networks within seconds. This project implements an end-to-end **Machine Learning–based Network Intrusion Detection System (NIDS)** trained on the **CIC-DDoS2019** benchmark dataset (Canadian Institute for Cybersecurity, University of New Brunswick).

The system performs both:
- **Binary Classification**: Distinguishing `Normal` vs. `Attack` traffic.
- **Multiclass Classification**: Classifying flows into **12 categories** (`Normal`, `DrDoS_DNS`, `DrDoS_LDAP`, `DrDoS_MSSQL`, `DrDoS_NetBIOS`, `DrDoS_NTP`, `DrDoS_SNMP`, `DrDoS_SSDP`, `DrDoS_UDP`, `Syn`, `TFTP`, `UDP-lag`).

Four supervised ML algorithms — **Decision Tree**, **Random Forest**, **Support Vector Machine (SVM)**, and **XGBoost** — were evaluated on the exact same leakage-free stratified train/test split (`167,468` training flows / `41,867` test flows). **XGBoost** achieved the highest performance on both tasks:
- **Binary Detection**: **99.97%** accuracy, **99.98%** recall, **99.99%** precision, **99.98%** F1-score, **0.999998** ROC-AUC, and **0.060%** false alarm rate.
- **Multiclass Classification**: **83.10%** accuracy, **83.04%** weighted F1, and **73.26%** macro-averaged F1 across all 12 categories (`Normal`: 99.92% F1, `DrDoS_NTP`: 99.67% F1, `TFTP`: 99.56% F1, `Syn`: 91.51% F1).

The trained models are integrated into a 9-page interactive **Streamlit SOC Dashboard** supporting CSV upload, traffic visualization, single-flow inspection, live-stream simulation, model comparison, confusion matrices, and prioritized security alerts.

---

## 2. Dataset & Preprocessing

- **Source**: **CIC-DDoS2019** (`15C` curated split, 14 CICFlowMeter network-flow features + `Label`, **600,000** raw flows).
- **Data Cleaning**:
  - Normalized column headers and mapped `BENIGN` → `Normal`.
  - Checked `inf`/`NaN` values (**0** invalid rows).
  - Removed **390,665** exact duplicate flow records (common in high-rate DDoS floods) *before* splitting to guarantee zero train/test leakage, leaving **209,335** unique flows.
- **Stratified 80/20 Split**:
  - **Training set**: **167,468** unique flows across all 12 classes.
  - **Test set**: **41,867** unique flows across all 12 classes.
  - Applied **square-root balanced sample weights** during training to improve recall on smaller attack classes (`DrDoS_NetBIOS`, `DrDoS_LDAP`).
- **Feature Selection** (fit on training split only):
  - Dropped **1** collinear feature (`act_data_pkt_fwd`, `|r| > 0.995`), retaining **13** informative flow features.

---

## 3. Experimental Results

### 3.1 Binary Classification (Normal vs. Attack)

| Model | Accuracy | Precision | Recall | F1-Score | Train Time (s) | Predict Time (s) | Selected |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Decision Tree | 0.9995 | 0.9997 | 0.9996 | 0.9997 | 0.53 | 0.01 | |
| Random Forest | 0.9995 | 0.9997 | 0.9997 | 0.9997 | 7.18 | 0.28 | |
| SVM (RBF, 30k sub.) | 0.9984 | 0.9994 | 0.9986 | 0.9990 | 3.89 | 2.37 | |
| **XGBoost** | **0.9997** | **0.9999** | **0.9998** | **0.9998** | **3.20** | **0.17** | **★ Best** |

- **XGBoost Binary Diagnostics**: ROC-AUC = **0.999998**, False Positive Rate = **0.060%**, False Negative Rate = **0.018%**.

### 3.2 Multiclass Classification (12 Categories — Macro-Averaged)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Train Time (s) | Predict Time (s) | Selected |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Decision Tree | 0.8084 | 0.6873 | 0.7128 | 0.6960 | 1.51 | 0.02 | |
| Random Forest | 0.7934 | 0.6681 | 0.6784 | 0.6724 | 11.45 | 0.93 | |
| SVM (RBF, 30k sub.) | 0.8131 | 0.6959 | 0.7063 | 0.6900 | 37.26 | 104.76 | |
| **XGBoost** | **0.8310** | **0.7244** | **0.7450** | **0.7326** | **46.24** | **1.51** | **★ Best** |

### 3.3 Per-Category Performance (Best Model: XGBoost)

| Category | Precision | Recall | F1-Score | Test Support |
|---|---:|---:|---:|---:|
| Normal | 0.9990 | 0.9993 | 0.9992 | 8,321 |
| DrDoS_NTP | 0.9979 | 0.9955 | 0.9967 | 9,138 |
| TFTP | 0.9987 | 0.9926 | 0.9956 | 5,412 |
| Syn | 0.8701 | 0.9649 | 0.9151 | 1,111 |
| DrDoS_MSSQL | 0.8388 | 0.8909 | 0.8640 | 2,429 |
| UDP-lag | 0.8345 | 0.7593 | 0.7951 | 2,709 |
| DrDoS_SNMP | 0.7070 | 0.8113 | 0.7555 | 1,240 |
| DrDoS_DNS | 0.5796 | 0.4818 | 0.5262 | 1,073 |
| DrDoS_LDAP | 0.4979 | 0.5570 | 0.5258 | 632 |
| DrDoS_UDP | 0.5035 | 0.5015 | 0.5025 | 4,792 |
| DrDoS_SSDP | 0.4979 | 0.4855 | 0.4916 | 4,772 |
| DrDoS_NetBIOS | 0.3684 | 0.5000 | 0.4242 | 238 |
| **Macro Avg** | **0.7244** | **0.7450** | **0.7326** | **41,867** |
| **Weighted Avg** | **0.8310** | **0.8310** | **0.8304** | **41,867** |

**Scientific Insight**: Binary separation of `Normal` vs. `DDoS` is nearly perfect (99.97%), while fine-grained separation among UDP-based reflection floods (`DrDoS_UDP`, `DrDoS_SSDP`, `DrDoS_NetBIOS`, `DrDoS_DNS`, `DrDoS_LDAP`) is naturally harder without raw port numbers because those UDP floods share nearly identical packet-size and inter-arrival-time distributions. Even so, **XGBoost** outperforms all other algorithms by +1.8% to +3.8% accuracy and +3.7% to +6.0% macro-F1.

---

## 4. Strengths, Limitations & Future Work

- **Strengths**: Leakage-free deduplication before splitting, 12-class DDoS taxonomy, 4-algorithm benchmark, CLI batch tool, Jupyter notebook, and 9-page interactive Streamlit SOC dashboard.
- **Limitations**: UDP reflection sub-types overlap when port numbers are excluded; real-world networks experience domain shift and zero-day attacks; live monitoring currently replays recorded flows.
- **Future Work**: Live packet/flow capture via CICFlowMeter/Zeek, unsupervised anomaly detection for zero-day threats, and SHAP explainability per alert.
