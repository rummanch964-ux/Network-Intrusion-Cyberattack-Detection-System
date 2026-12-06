r"""AegisFlow Web Application Server (Starlette + Uvicorn + CIC-DDoS2019 ML Engine).

Run with:
    python run_web.py
    or: .\.venv\Scripts\python.exe web/server.py
"""
from __future__ import annotations

import io
import json
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import uvicorn  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, recall_score  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import FileResponse, JSONResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402

from src import config as C  # noqa: E402
from src.data_loader import map_label  # noqa: E402
from src.predictor import get_predictor  # noqa: E402
from web.auth import (  # noqa: E402
    add_history_entry,
    authenticate,
    clear_user_history,
    get_user_history,
    register_user,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

MITIGATION_TIPS = {
    "Normal": [
        "No malicious traffic signatures were found in these flows.",
        "Continue routine network flow monitoring and keep baselines updated.",
        "Archive this scan report for compliance and audit history.",
    ],
    "DrDoS_DNS": [
        "Block or rate-limit inbound UDP port 53 responses from unrequested external resolvers.",
        "Enable Response Rate Limiting (RRL) and disable open recursion on internal DNS servers.",
        "Activate upstream DDoS scrubbing / BGP Flowspec rules for amplified DNS bursts.",
    ],
    "DrDoS_NTP": [
        "Block UDP port 123 monlist amplification traffic at the perimeter firewall.",
        "Upgrade NTP daemons and disable `monlist` queries (`disable monitor` in ntp.conf).",
        "Apply ingress rate-limiting on UDP/123 and notify your ISP if saturation persists.",
    ],
    "DrDoS_LDAP": [
        "Filter inbound CLDAP (UDP port 389) traffic at the network edge immediately.",
        "Ensure internal LDAP/Active Directory servers are never exposed to the public internet.",
        "Enable flow-based anomaly rate limiting on UDP reflection ports.",
    ],
    "DrDoS_MSSQL": [
        "Drop external UDP port 1434 (SQL Server Resolution Protocol) traffic at perimeter routers.",
        "Restrict database access strictly to trusted internal VLANs and VPN subnets.",
        "Audit firewall rules for exposed SQL services and enable volumetric DDoS protection.",
    ],
    "DrDoS_SNMP": [
        "Block inbound UDP port 161/162 traffic from untrusted external networks.",
        "Disable SNMPv1/v2c public community strings and migrate to authenticated SNMPv3.",
        "Isolate network management interfaces onto a dedicated out-of-band VLAN.",
    ],
    "DrDoS_SSDP": [
        "Drop external UDP port 1900 (UPnP/SSDP) packets at the edge firewall.",
        "Disable UPnP on perimeter routers and IoT/workstation subnets.",
        "Apply per-IP UDP packet-rate thresholds to prevent bandwidth exhaustion.",
    ],
    "DrDoS_NetBIOS": [
        "Block external UDP ports 137–139 and TCP 445 at the network perimeter.",
        "Disable NetBIOS over TCP/IP on endpoints where it is not required.",
        "Monitor internal hosts for lateral reconnaissance or spoofing.",
    ],
    "DrDoS_UDP": [
        "Enable dynamic UDP flood rate-limiting and drop malformed or high-rate UDP bursts.",
        "Engage upstream DDoS scrubbing or cloud WAF/CDN protection.",
        "Inspect destination services to confirm no critical application ports are saturated.",
    ],
    "Syn": [
        "Enable TCP SYN Cookies (`net.ipv4.tcp_syncookies=1`) on target servers and load balancers.",
        "Shorten SYN-ACK retransmission timeouts and increase the SYN backlog queue.",
        "Rate-limit new TCP SYN connections per source IP at the edge firewall.",
    ],
    "TFTP": [
        "Block inbound UDP port 69 (TFTP) at the perimeter firewall immediately.",
        "Restrict TFTP provisioning servers to isolated internal management VLANs only.",
        "Apply ingress UDP packet filtering to stop reflected amplification traffic.",
    ],
    "UDP-lag": [
        "Apply Quality-of-Service (QoS) traffic shaping to protect latency-sensitive traffic.",
        "Throttle abnormal high-rate UDP burst sources at the access switch or firewall.",
        "Monitor link utilization and isolate compromised internal endpoints if originating locally.",
    ],
}

_HOLDOUT_CACHE: pd.DataFrame | None = None
_METRICS_CACHE: dict | None = None


def get_holdout() -> pd.DataFrame:
    global _HOLDOUT_CACHE
    if _HOLDOUT_CACHE is None:
        _HOLDOUT_CACHE = pd.read_parquet(C.PROCESSED_DIR / "holdout_sample.parquet")
    return _HOLDOUT_CACHE


def get_metrics() -> dict:
    global _METRICS_CACHE
    if _METRICS_CACHE is None:
        _METRICS_CACHE = json.loads(C.METRICS_FILE.read_text(encoding="utf-8"))
    return _METRICS_CACHE


def _summarize_prediction(
    df: pd.DataFrame,
    res: pd.DataFrame,
    truth: pd.Series | None,
    source: str,
    mode: str,
    binary_model: str,
    multi_model: str,
    elapsed: float,
) -> dict:
    n = len(res)
    n_att = int((res["Prediction"] == "Attack").sum())
    n_norm = n - n_att
    attack_ratio = n_att / max(n, 1)
    avg_attack_prob = float(res["Attack Probability"].mean()) if n else 0.0

    att_rows = res[res["Prediction"] == "Attack"]
    cat_counts = {str(k): int(v) for k, v in res["Attack Category"].value_counts().items()}
    att_cat_counts = {str(k): int(v) for k, v in att_rows["Attack Category"].value_counts().items()}
    top_attack = next(iter(att_cat_counts.keys()), "Normal")

    if n_att == 0:
        risk_score = int(round(avg_attack_prob * 100))
        risk_level = "SAFE"
        risk_badge = "LOW RISK — LIKELY SAFE"
        headline = f"All {n:,} network flow(s) appear legitimate and benign."
    else:
        max_p = float(att_rows["Attack Probability"].max())
        risk_score = int(round(max(attack_ratio * 100, max_p * 100) if n == 1 else min(99, max(55, attack_ratio * 100 + 25))))
        if n == 1:
            risk_score = int(round(float(res["Attack Probability"].iloc[0]) * 100))
        sev = C.SEVERITY.get(top_attack, "High")
        if risk_score >= 70 or sev == "Critical":
            risk_level = "ATTACK"
            risk_badge = "HIGH RISK — CYBERATTACK DETECTED"
        else:
            risk_level = "MEDIUM"
            risk_badge = "MEDIUM RISK — SUSPICIOUS TRAFFIC"
        headline = (
            f"Detected {n_att:,} malicious flow(s) out of {n:,} ({attack_ratio:.1%}). "
            f"Dominant threat vector is {top_attack}: {C.ATTACK_DESCRIPTIONS.get(top_attack, '')}"
        )

    # Top detected threat cards
    detected_threats = []
    for cat, cnt in list(att_cat_counts.items())[:6]:
        sub = att_rows[att_rows["Attack Category"] == cat]
        detected_threats.append({
            "category": cat,
            "count": cnt,
            "share": round(cnt / max(n_att, 1) * 100, 1),
            "severity": C.SEVERITY.get(cat, "High"),
            "avg_confidence": round(float(sub["Attack Probability"].mean()) * 100, 1),
            "description": C.ATTACK_DESCRIPTIONS.get(cat, ""),
        })

    # Ground-truth evaluation if Label column present
    gt = None
    if truth is not None:
        y_bin = (truth != C.NORMAL_LABEL).astype(int)
        p_bin = (res["Prediction"] == "Attack").astype(int)
        gt = {
            "binary_accuracy": round(float(accuracy_score(y_bin, p_bin)) * 100, 2),
            "attack_recall": round(float(recall_score(y_bin, p_bin, zero_division=0)) * 100, 2),
            "multiclass_accuracy": round(float(accuracy_score(truth, res["Attack Category"])) * 100, 2),
            "macro_f1": round(float(f1_score(truth, res["Attack Category"], average="macro", zero_division=0)) * 100, 2),
        }

    # Preview rows (prioritize malicious flows)
    preview_df = pd.concat([res.reset_index(drop=True), df.reset_index(drop=True)], axis=1)
    if truth is not None:
        preview_df["True Category"] = truth.values
    preview_cols = [
        c for c in ["Prediction", "Attack Category", "Severity", "Attack Probability",
                    "True Category", "Flow Duration", "Flow Packets/s", "Packet Length Mean", "Subflow Fwd Bytes"]
        if c in preview_df.columns
    ]
    flagged = preview_df[preview_df["Prediction"] == "Attack"]
    sample_rows = (flagged if len(flagged) else preview_df)[preview_cols].head(50).to_dict(orient="records")

    return {
        "id": secrets.token_hex(6),
        "timestamp": datetime.now().strftime("%I:%M %p"),
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source": source,
        "mode": mode,
        "binary_model": binary_model,
        "multi_model": multi_model,
        "elapsed_sec": round(elapsed, 2),
        "total_flows": n,
        "normal_flows": n_norm,
        "attack_flows": n_att,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "risk_badge": risk_badge,
        "top_attack": top_attack,
        "headline": headline,
        "mitigation_tips": MITIGATION_TIPS.get(top_attack, MITIGATION_TIPS["DrDoS_UDP"]),
        "category_counts": cat_counts,
        "detected_threats": detected_threats,
        "ground_truth": gt,
        "sample_rows": sample_rows,
    }


# ----------------------------------------------------------------------------
# API Routes
# ----------------------------------------------------------------------------
async def index_page(request: Request):
    return FileResponse(STATIC_INDEX)


async def api_overview(request: Request):
    pred = get_predictor()
    m = get_metrics()
    return JSONResponse({
        "meta": pred.meta,
        "best_models": m["best_models"],
        "results": m["results"],
        "feature_importance": m["feature_importance"],
        "descriptions": C.ATTACK_DESCRIPTIONS,
        "severity": C.SEVERITY,
    })


async def api_login(request: Request):
    body = await request.json()
    user = authenticate(body.get("email", ""), body.get("password", ""))
    if not user:
        return JSONResponse({"ok": False, "error": "Invalid email or password."}, status_code=401)
    return JSONResponse({"ok": True, "user": user})


async def api_signup(request: Request):
    body = await request.json()
    ok, msg, user = register_user(body.get("email", ""), body.get("password", ""), body.get("full_name", ""))
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "user": user})


async def api_history(request: Request):
    email = request.query_params.get("email", "")
    return JSONResponse({"history": get_user_history(email) if email else []})


async def api_clear_history(request: Request):
    body = await request.json()
    email = body.get("email", "")
    if email:
        clear_user_history(email)
    return JSONResponse({"ok": True})


async def api_scan_csv(request: Request):
    pred = get_predictor()
    form = await request.form()
    email = str(form.get("email", ""))
    bmodel = str(form.get("binary_model") or pred.best["binary"])
    mmodel = str(form.get("multi_model") or pred.best["multiclass"])
    demo_key = form.get("demo")

    if demo_key:
        demo_map = {
            "balanced": ROOT / "test_network_flows_cicddos2019.csv",
            "labeled": C.SAMPLE_DIR / "sample_traffic_labeled.csv",
            "unlabeled": C.SAMPLE_DIR / "sample_traffic_unlabeled.csv",
        }
        path = demo_map.get(str(demo_key), C.SAMPLE_DIR / "sample_traffic_labeled.csv")
        if not path.exists():
            path = C.SAMPLE_DIR / "sample_traffic_labeled.csv"
        df = pd.read_csv(path)
        source = path.name
    else:
        upload = form.get("file")
        if upload is None:
            return JSONResponse({"error": "No CSV file uploaded."}, status_code=400)
        raw_bytes = await upload.read()
        source = getattr(upload, "filename", "uploaded.csv")
        try:
            if source.endswith(".parquet"):
                df = pd.read_parquet(io.BytesIO(raw_bytes))
            else:
                df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False, encoding="latin-1")
        except Exception as exc:
            return JSONResponse({"error": f"Could not parse file: {exc}"}, status_code=400)

    missing = pred.missing_features(df)
    if missing:
        return JSONResponse(
            {"error": f"Missing {len(missing)} required CIC-DDoS2019 feature(s): {', '.join(missing[:8])}"},
            status_code=400,
        )

    t0 = time.perf_counter()
    res = pred.predict(df, bmodel, mmodel)
    elapsed = time.perf_counter() - t0
    truth = pred.true_labels(df)

    report = _summarize_prediction(df, res, truth, source, "CSV BATCH", bmodel, mmodel, elapsed)
    if email:
        add_history_entry(email, report)
    return JSONResponse(report)


async def api_sample_flow(request: Request):
    cat = request.query_params.get("category", "Any")
    hold = get_holdout()
    true_cats = hold[C.LABEL_COL].map(map_label)
    pool = hold if cat == "Any" else hold[true_cats == cat]
    if pool.empty:
        pool = hold
    row = pool.sample(1).iloc[0]
    pred = get_predictor()
    features = {f: round(float(row[f]), 4) for f in pred.features if f in row.index}
    return JSONResponse({
        "true_label": str(row[C.LABEL_COL]),
        "true_category": map_label(str(row[C.LABEL_COL])),
        "features": features,
    })


async def api_scan_single(request: Request):
    pred = get_predictor()
    body = await request.json()
    feats = body.get("features", {})
    email = body.get("email", "")
    true_label = body.get("true_label")

    row_data = {f: float(feats.get(f, pred.medians.get(f, 0.0))) for f in pred.features}
    df = pd.DataFrame([row_data])
    if true_label:
        df[C.LABEL_COL] = true_label

    t0 = time.perf_counter()
    res = pred.predict(df)
    elapsed = time.perf_counter() - t0
    truth = pred.true_labels(df)

    # Compare all 4 models on this exact flow
    model_votes = []
    for name in pred.meta["models_trained"]:
        r_m = pred.predict(df, name, name).iloc[0]
        model_votes.append({
            "model": name,
            "prediction": r_m["Prediction"],
            "probability": round(float(r_m["Attack Probability"]) * 100, 1),
            "category": r_m["Attack Category"],
            "confidence": round(float(r_m["Category Confidence"]) * 100, 1),
        })

    source = f"Single Flow ({true_label or 'Custom'})"
    report = _summarize_prediction(df, res, truth, source, "SINGLE FLOW", pred.best["binary"], pred.best["multiclass"], elapsed)
    report["model_votes"] = model_votes
    if email:
        add_history_entry(email, report)
    return JSONResponse(report)


async def api_live_batch(request: Request):
    size = min(300, max(10, int(request.query_params.get("size", "60"))))
    hold = get_holdout()
    pred = get_predictor()
    chunk = hold.sample(size)
    t0 = time.perf_counter()
    res = pred.predict(chunk)
    elapsed = time.perf_counter() - t0
    n_att = int((res["Prediction"] == "Attack").sum())
    cat_counts = {str(k): int(v) for k, v in res["Attack Category"].value_counts().items()}
    att = res[res["Prediction"] == "Attack"].head(8)
    alerts = []
    now = datetime.now().strftime("%H:%M:%S")
    for idx, rr in att.iterrows():
        raw_row = chunk.iloc[idx]
        alerts.append({
            "time": now,
            "category": rr["Attack Category"],
            "severity": rr["Severity"],
            "probability": round(float(rr["Attack Probability"]) * 100, 1),
            "flow_pkts_s": round(float(raw_row.get("Flow Packets/s", 0)), 1),
        })
    return JSONResponse({
        "time": now,
        "total": len(res),
        "attacks": n_att,
        "normal": len(res) - n_att,
        "elapsed_ms": round(elapsed * 1000, 1),
        "category_counts": cat_counts,
        "alerts": alerts,
    })


routes = [
    Route("/", index_page),
    Route("/api/overview", api_overview),
    Route("/api/auth/login", api_login, methods=["POST"]),
    Route("/api/auth/signup", api_signup, methods=["POST"]),
    Route("/api/history", api_history),
    Route("/api/history/clear", api_clear_history, methods=["POST"]),
    Route("/api/scan/csv", api_scan_csv, methods=["POST"]),
    Route("/api/sample-flow", api_sample_flow),
    Route("/api/scan/single", api_scan_single, methods=["POST"]),
    Route("/api/live-batch", api_live_batch),
]

app = Starlette(routes=routes)

def _pick_free_port(preferred: int = 8000) -> int:
    import socket
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    import threading
    import webbrowser

    port = _pick_free_port(8000)
    url = f"http://127.0.0.1:{port}"
    print(f"Starting AegisFlow Web Application at {url} ...")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
