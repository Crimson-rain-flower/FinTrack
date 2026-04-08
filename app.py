from flask import Flask, jsonify, render_template, request
from dataset import get_data
from risk_engine import compute_risk_scores, detect_anomalies, get_summary_stats
import pandas as pd

app = Flask(__name__)

# Load & process data once at startup
print("Loading FinTrack dataset...")
CUSTOMERS_DF, TXNS_DF = get_data()
TXNS_DF = detect_anomalies(TXNS_DF)
RISK_SCORES = compute_risk_scores(CUSTOMERS_DF, TXNS_DF)
SUMMARY = get_summary_stats(CUSTOMERS_DF, TXNS_DF, RISK_SCORES)
print(f"Loaded {len(TXNS_DF)} transactions, {len(CUSTOMERS_DF)} customers.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/summary")
def summary():
    return jsonify(SUMMARY)


@app.route("/api/transactions")
def transactions():
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 50))
    filter_suspicious = request.args.get("suspicious", "false").lower() == "true"
    search = request.args.get("search", "").strip().lower()

    df = TXNS_DF.copy()
    if filter_suspicious:
        df = df[df["is_laundering"] == 1]
    if search:
        df = df[
            df["sender_id"].str.lower().str.contains(search) |
            df["receiver_id"].str.lower().str.contains(search) |
            df["tx_id"].str.lower().str.contains(search) |
            df["pattern"].str.lower().str.contains(search)
        ]

    total = len(df)
    df = df.sort_values("timestamp", ascending=False)
    df_page = df.iloc[(page - 1) * per_page: page * per_page]

    return jsonify({
        "total": total,
        "page": page,
        "per_page": per_page,
        "transactions": df_page.to_dict(orient="records")
    })


@app.route("/api/risk_scores")
def risk_scores():
    scores = list(RISK_SCORES.values())
    scores.sort(key=lambda x: x["risk_score"], reverse=True)
    # Remove risk_components for list view (included in detail)
    simplified = [{k: v for k, v in s.items() if k != "risk_components"} for s in scores]
    return jsonify(simplified)


@app.route("/api/customer/<customer_id>")
def customer_detail(customer_id):
    if customer_id not in RISK_SCORES:
        return jsonify({"error": "Not found"}), 404

    cust_score = RISK_SCORES[customer_id]

    # Get this customer's transactions
    df = TXNS_DF[
        (TXNS_DF["sender_id"] == customer_id) |
        (TXNS_DF["receiver_id"] == customer_id)
    ].copy()
    df = df.sort_values("timestamp", ascending=False)

    # Monthly volume for sparkline
    df["month"] = pd.to_datetime(df["timestamp"]).dt.to_period("M").astype(str)
    monthly = df.groupby("month")["amount"].sum().reset_index()
    monthly_data = monthly.to_dict(orient="records")

    return jsonify({
        **cust_score,
        "transactions": df.head(20).to_dict(orient="records"),
        "monthly_volume": monthly_data
    })


@app.route("/api/chart/txn_volume_over_time")
def txn_volume_chart():
    df = TXNS_DF.copy()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.to_period("W").astype(str)
    normal = df[df["is_laundering"] == 0].groupby("date")["amount"].sum()
    suspicious = df[df["is_laundering"] == 1].groupby("date")["amount"].sum()
    all_dates = sorted(set(normal.index) | set(suspicious.index))
    return jsonify({
        "labels": all_dates,
        "normal": [round(normal.get(d, 0), 2) for d in all_dates],
        "suspicious": [round(suspicious.get(d, 0), 2) for d in all_dates]
    })


@app.route("/api/chart/pattern_breakdown")
def pattern_chart():
    df = TXNS_DF[TXNS_DF["is_laundering"] == 1]
    counts = df["pattern"].value_counts().to_dict()
    return jsonify({"labels": list(counts.keys()), "values": list(counts.values())})


@app.route("/api/chart/tx_type_dist")
def tx_type_chart():
    counts = TXNS_DF["tx_type"].value_counts().to_dict()
    return jsonify({"labels": list(counts.keys()), "values": list(counts.values())})


@app.route("/api/chart/hourly_activity")
def hourly_chart():
    df = TXNS_DF.copy()
    normal_h = df[df["is_laundering"] == 0].groupby("hour").size()
    suspicious_h = df[df["is_laundering"] == 1].groupby("hour").size()
    hours = list(range(24))
    return jsonify({
        "labels": [f"{h:02d}:00" for h in hours],
        "normal": [int(normal_h.get(h, 0)) for h in hours],
        "suspicious": [int(suspicious_h.get(h, 0)) for h in hours]
    })


@app.route("/api/chart/amount_distribution")
def amount_dist_chart():
    df = TXNS_DF.copy()
    bins = [0, 10000, 50000, 100000, 500000, 1000000, float("inf")]
    labels = ["<10K", "10K-50K", "50K-100K", "100K-500K", "500K-1M", ">1M"]
    df["bucket"] = pd.cut(df["amount"], bins=bins, labels=labels)
    normal_dist = df[df["is_laundering"] == 0]["bucket"].value_counts().reindex(labels, fill_value=0)
    susp_dist = df[df["is_laundering"] == 1]["bucket"].value_counts().reindex(labels, fill_value=0)
    return jsonify({
        "labels": labels,
        "normal": normal_dist.tolist(),
        "suspicious": susp_dist.tolist()
    })


if __name__ == "__main__":
    app.run(debug=True, port=5050)
