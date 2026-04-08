"""
FinTrack Risk Scoring Engine
Implements real AML risk indicators used by banks:
- Velocity checks (transaction frequency)
- Structuring detection (amounts just under threshold)
- Network analysis (fan-in/fan-out)
- KYC / geographic risk
- Behavioral anomaly (deviation from baseline)
- Round-trip detection
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from collections import defaultdict


STRUCTURING_THRESHOLD = 50000  # RBI/FinCEN reporting threshold (₹50,000 equivalent)
HIGH_AMOUNT_THRESHOLD = 500000
RAPID_TX_WINDOW_HOURS = 24
RAPID_TX_COUNT = 5


def compute_risk_scores(customers_df, txns_df):
    scores = {}

    # Pre-group transactions
    sent = txns_df.groupby("sender_id")
    received = txns_df.groupby("receiver_id")
    txns_df["timestamp"] = pd.to_datetime(txns_df["timestamp"])

    for _, cust in customers_df.iterrows():
        cid = cust["customer_id"]
        risk_components = {}

        # Transactions involving this customer
        s_txns = txns_df[txns_df["sender_id"] == cid]
        r_txns = txns_df[txns_df["receiver_id"] == cid]
        all_txns = pd.concat([s_txns, r_txns])

        total_sent = s_txns["amount"].sum()
        total_received = r_txns["amount"].sum()
        tx_count = len(all_txns)

        # 1. KYC Risk Score (0-25)
        kyc_map = {"LOW": 0, "MEDIUM": 12, "HIGH": 25}
        risk_components["kyc_risk"] = kyc_map.get(cust["kyc_risk"], 0)

        # 2. High-value transaction score (0-20)
        high_val_txns = all_txns[all_txns["amount"] > HIGH_AMOUNT_THRESHOLD]
        hv_score = min(20, len(high_val_txns) * 4)
        risk_components["high_value"] = hv_score

        # 3. Structuring / Smurfing Detection (0-25)
        # Multiple transactions just under reporting threshold
        struct_txns = all_txns[
            (all_txns["amount"] >= STRUCTURING_THRESHOLD * 0.85) &
            (all_txns["amount"] < STRUCTURING_THRESHOLD)
        ]
        struct_score = min(25, len(struct_txns) * 5)
        risk_components["structuring"] = struct_score

        # 4. Velocity Score - rapid transactions in short window (0-20)
        if tx_count > 0 and len(all_txns) > 1:
            all_txns_sorted = all_txns.sort_values("timestamp")
            # Count transactions in any 24h window
            max_in_window = 0
            for i, row in all_txns_sorted.iterrows():
                window_end = row["timestamp"] + pd.Timedelta(hours=RAPID_TX_WINDOW_HOURS)
                in_window = all_txns_sorted[
                    (all_txns_sorted["timestamp"] >= row["timestamp"]) &
                    (all_txns_sorted["timestamp"] <= window_end)
                ]
                max_in_window = max(max_in_window, len(in_window))
            velocity_score = min(20, max(0, (max_in_window - 3) * 3))
        else:
            velocity_score = 0
        risk_components["velocity"] = velocity_score

        # 5. Network Centrality / Fan-in Fan-out (0-15)
        unique_senders = s_txns["receiver_id"].nunique()
        unique_receivers = r_txns["sender_id"].nunique()
        network_score = min(15, (unique_senders + unique_receivers) // 3)
        risk_components["network"] = network_score

        # 6. Round-trip detection (0-15)
        sent_to = set(s_txns["receiver_id"].unique())
        received_from = set(r_txns["sender_id"].unique())
        round_trips = sent_to.intersection(received_from)
        rt_score = min(15, len(round_trips) * 5)
        risk_components["round_trip"] = rt_score

        # 7. Off-hours transactions (0-10)
        if tx_count > 0:
            off_hours = all_txns[
                (all_txns["timestamp"].dt.hour < 6) |
                (all_txns["timestamp"].dt.hour > 22)
            ]
            oh_score = min(10, len(off_hours) * 2)
        else:
            oh_score = 0
        risk_components["off_hours"] = oh_score

        # 8. Cash-heavy transactions (0-10)
        cash_types = ["CASH_DEPOSIT", "CASH_WITHDRAWAL"]
        cash_txns = all_txns[all_txns["tx_type"].isin(cash_types)]
        cash_score = min(10, len(cash_txns) * 2)
        risk_components["cash_heavy"] = cash_score

        total_score = sum(risk_components.values())
        total_score = min(100, total_score)

        if total_score >= 70:
            risk_level = "CRITICAL"
        elif total_score >= 45:
            risk_level = "HIGH"
        elif total_score >= 25:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        scores[cid] = {
            "customer_id": cid,
            "name": cust["name"],
            "account_id": cust["account_id"],
            "bank": cust["bank"],
            "kyc_risk": cust["kyc_risk"],
            "country": cust["country"],
            "risk_score": total_score,
            "risk_level": risk_level,
            "risk_components": risk_components,
            "tx_count": tx_count,
            "total_sent": round(total_sent, 2),
            "total_received": round(total_received, 2),
            "suspicious_txns": int(txns_df[
                ((txns_df["sender_id"] == cid) | (txns_df["receiver_id"] == cid)) &
                (txns_df["is_laundering"] == 1)
            ].shape[0])
        }

    return scores


def detect_anomalies(txns_df):
    """Isolation Forest anomaly detection on transaction amounts & patterns"""
    features = txns_df[["amount", "hour"]].copy()
    features["tx_type_enc"] = pd.Categorical(txns_df["tx_type"]).codes

    clf = IsolationForest(contamination=0.15, random_state=42)
    txns_df = txns_df.copy()
    txns_df["anomaly_score"] = clf.fit_predict(features)
    txns_df["is_anomaly"] = (txns_df["anomaly_score"] == -1).astype(int)
    return txns_df


def get_summary_stats(customers_df, txns_df, risk_scores):
    total_customers = len(customers_df)
    total_txns = len(txns_df)
    total_volume = txns_df["amount"].sum()
    flagged_txns = txns_df[txns_df["is_laundering"] == 1]
    suspicious_count = len(flagged_txns)
    suspicious_volume = flagged_txns["amount"].sum()

    risk_dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for v in risk_scores.values():
        risk_dist[v["risk_level"]] += 1

    patterns = txns_df[txns_df["is_laundering"] == 1]["pattern"].value_counts().to_dict()

    return {
        "total_customers": total_customers,
        "total_txns": total_txns,
        "total_volume": round(total_volume, 2),
        "suspicious_txns": suspicious_count,
        "suspicious_volume": round(suspicious_volume, 2),
        "detection_rate": round(suspicious_count / total_txns * 100, 1),
        "risk_distribution": risk_dist,
        "patterns_detected": patterns,
        "avg_risk_score": round(
            sum(v["risk_score"] for v in risk_scores.values()) / len(risk_scores), 1
        )
    }
