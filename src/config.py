"""Central configuration for the Network Intrusion Detection System (NIDS)."""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "cicddos2019"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_FILE = REPORTS_DIR / "metrics.json"
METADATA_FILE = MODELS_DIR / "metadata.json"

for _d in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Dataset (CIC-DDoS2019, Canadian Institute for Cybersecurity — 15C curated split)
# ----------------------------------------------------------------------------
DATASET_NAME = "CIC-DDoS2019 (Canadian Institute for Cybersecurity)"
HF_BASE_URL = "https://huggingface.co/datasets/RonaldoMPF/CIC-DDoS2019-15C/resolve/main"
DATASET_FILES = [
    "train.csv",
    "test.csv",
]

LABEL_COL = "Label"
BINARY_COL = "is_attack"
CATEGORY_COL = "attack_category"

NORMAL_LABEL = "Normal"

# Map CIC-DDoS2019 labels -> clean attack categories used for multiclass.
LABEL_MAP = {
    "BENIGN": "Normal",
    "DrDoS_DNS": "DrDoS_DNS",
    "DrDoS_LDAP": "DrDoS_LDAP",
    "DrDoS_MSSQL": "DrDoS_MSSQL",
    "DrDoS_NetBIOS": "DrDoS_NetBIOS",
    "DrDoS_NTP": "DrDoS_NTP",
    "DrDoS_SNMP": "DrDoS_SNMP",
    "DrDoS_SSDP": "DrDoS_SSDP",
    "DrDoS_UDP": "DrDoS_UDP",
    "Syn": "Syn",
    "TFTP": "TFTP",
    "UDP-lag": "UDP-lag",
}

# Severity used by the dashboard's security alerts.
SEVERITY = {
    "Normal": "None",
    "DrDoS_DNS": "Critical",
    "DrDoS_NTP": "Critical",
    "DrDoS_LDAP": "Critical",
    "DrDoS_MSSQL": "Critical",
    "DrDoS_SNMP": "High",
    "DrDoS_SSDP": "High",
    "DrDoS_NetBIOS": "High",
    "DrDoS_UDP": "High",
    "Syn": "Critical",
    "TFTP": "High",
    "UDP-lag": "Medium",
}

ATTACK_DESCRIPTIONS = {
    "Normal": "Legitimate, benign network traffic.",
    "DrDoS_DNS": "DNS reflection/amplification DDoS — exploits open DNS resolvers to flood targets.",
    "DrDoS_LDAP": "LDAP reflection/amplification DDoS — abuses Connectionless LDAP (CLDAP) servers.",
    "DrDoS_MSSQL": "MSSQL reflection/amplification DDoS — exploits MS SQL Server Resolution Protocol.",
    "DrDoS_NetBIOS": "NetBIOS reflection/amplification DDoS — abuses NetBIOS name-service responses.",
    "DrDoS_NTP": "NTP reflection/amplification DDoS — abuses NTP monlist commands for massive amplification.",
    "DrDoS_SNMP": "SNMP reflection/amplification DDoS — exploits misconfigured SNMP devices.",
    "DrDoS_SSDP": "SSDP reflection/amplification DDoS — abuses UPnP/SSDP discovery responses.",
    "DrDoS_UDP": "UDP flood DDoS — overwhelms random ports with high-rate UDP packets.",
    "Syn": "TCP SYN Flood — exhausts server connection tables with half-open TCP handshakes.",
    "TFTP": "TFTP reflection/amplification DDoS — abuses Trivial File Transfer Protocol servers.",
    "UDP-lag": "UDP-lag attack — disrupts real-time connections by saturating bandwidth with UDP bursts.",
}

# ----------------------------------------------------------------------------
# Preprocessing / sampling
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
# Keep all unique flows in CIC-DDoS2019 (210,681 after deduplication).
MAX_NORMAL_SAMPLES = 200_000
MAX_PER_ATTACK_CLASS = 60_000
# SVM (RBF kernel) scales ~O(n^2), so it is trained on a stratified subsample.
SVM_TRAIN_SAMPLES = 30_000

MODEL_NAMES = ["Decision Tree", "Random Forest", "SVM", "XGBoost"]
TASKS = ["binary", "multiclass"]


def model_file(task: str, model_name: str) -> Path:
    slug = model_name.lower().replace(" ", "_")
    return MODELS_DIR / f"{task}_{slug}.joblib"
