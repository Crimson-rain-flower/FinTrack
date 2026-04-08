"""
Synthetic AML Dataset Generator
Modeled after IBM AMLSim & PaySim patterns used in real bank fraud research.
Patterns included: smurfing, layering, round-tripping, rapid fan-in/fan-out.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

CUSTOMER_NAMES = [
    "Arjun Mehta", "Priya Sharma", "Rahul Gupta", "Sunita Patel", "Vikram Rao",
    "Deepika Nair", "Amit Joshi", "Kavita Singh", "Rohit Verma", "Anita Reddy",
    "Sanjay Kumar", "Meera Iyer", "Nikhil Das", "Pooja Mishra", "Suresh Pillai",
    "Ritu Bhatt", "Manish Tiwari", "Sneha Agarwal", "Karan Malhotra", "Divya Khanna",
    "Thomas Mathew", "Fatima Sheikh", "Ravi Chandra", "Leela Krishnan", "Arun Bose",
    "Shell Corp A", "Offshore Entity X", "Trading Ltd Y", "Holding Co Z", "Phantom Inc"
]

BANKS = ["HDFC Bank", "SBI", "ICICI Bank", "Axis Bank", "Kotak Mahindra",
         "Bank of Baroda", "Punjab National Bank", "Canara Bank"]

TX_TYPES = ["TRANSFER", "CASH_DEPOSIT", "CASH_WITHDRAWAL", "ONLINE_PAYMENT",
            "CHEQUE", "WIRE_TRANSFER", "CRYPTO_EXCHANGE"]

COUNTRIES = ["India", "India", "India", "India", "India", "India",
             "UAE", "Cayman Islands", "Switzerland", "Panama", "British Virgin Islands"]


def generate_customers(n=30):
    customers = []
    for i, name in enumerate(CUSTOMER_NAMES[:n]):
        is_high_risk = i >= 25  # last 5 are shell companies
        customers.append({
            "customer_id": f"CUST{1000 + i}",
            "name": name,
            "account_id": f"ACC{5000 + i}",
            "bank": random.choice(BANKS),
            "country": random.choice(COUNTRIES[:6]) if not is_high_risk else random.choice(COUNTRIES[6:]),
            "account_type": "CORPORATE" if is_high_risk else random.choice(["SAVINGS", "CURRENT", "SAVINGS"]),
            "kyc_risk": "HIGH" if is_high_risk else random.choice(["LOW", "LOW", "MEDIUM"]),
            "monthly_avg_txn": random.randint(5000, 50000) if not is_high_risk else random.randint(100000, 500000),
            "registration_date": (datetime(2020, 1, 1) + timedelta(days=random.randint(0, 1000))).strftime("%Y-%m-%d")
        })
    return customers


def generate_transactions(customers, n_normal=400, n_suspicious=80):
    transactions = []
    start_date = datetime(2024, 1, 1)
    tx_id = 1

    cust_ids = [c["customer_id"] for c in customers]
    acc_map = {c["customer_id"]: c["account_id"] for c in customers}
    high_risk_custs = [c["customer_id"] for c in customers if c["kyc_risk"] == "HIGH"]
    normal_custs = [c["customer_id"] for c in customers if c["kyc_risk"] != "HIGH"]

    # Normal transactions
    for _ in range(n_normal):
        sender = random.choice(normal_custs)
        receiver = random.choice([c for c in cust_ids if c != sender])
        amount = round(np.random.lognormal(mean=8, sigma=1.2), 2)
        date = start_date + timedelta(days=random.randint(0, 365), hours=random.randint(8, 20))
        transactions.append({
            "tx_id": f"TXN{tx_id:05d}",
            "timestamp": date.strftime("%Y-%m-%d %H:%M:%S"),
            "sender_id": sender,
            "sender_account": acc_map[sender],
            "receiver_id": receiver,
            "receiver_account": acc_map[receiver],
            "amount": amount,
            "tx_type": random.choice(TX_TYPES[:5]),
            "currency": "INR",
            "is_laundering": 0,
            "pattern": "NORMAL",
            "hour": date.hour
        })
        tx_id += 1

    # --- SUSPICIOUS PATTERNS (real AML typologies) ---

    # 1. SMURFING: multiple small deposits just under reporting threshold (₹50,000)
    for _ in range(15):
        main_acc = random.choice(high_risk_custs)
        date = start_date + timedelta(days=random.randint(0, 300))
        for j in range(random.randint(4, 8)):
            sender = random.choice(normal_custs)
            smurf_date = date + timedelta(hours=j * 2 + random.randint(0, 1))
            amount = round(random.uniform(45000, 49800), 2)
            transactions.append({
                "tx_id": f"TXN{tx_id:05d}",
                "timestamp": smurf_date.strftime("%Y-%m-%d %H:%M:%S"),
                "sender_id": sender,
                "sender_account": acc_map[sender],
                "receiver_id": main_acc,
                "receiver_account": acc_map[main_acc],
                "amount": amount,
                "tx_type": "CASH_DEPOSIT",
                "currency": "INR",
                "is_laundering": 1,
                "pattern": "SMURFING",
                "hour": smurf_date.hour
            })
            tx_id += 1

    # 2. LAYERING: rapid fund movement through multiple accounts
    for _ in range(10):
        date = start_date + timedelta(days=random.randint(0, 300))
        chain = random.sample(high_risk_custs + random.sample(normal_custs, 3), 4)
        amount = round(random.uniform(200000, 1000000), 2)
        for j in range(len(chain) - 1):
            layer_date = date + timedelta(minutes=j * 30 + random.randint(0, 15))
            transactions.append({
                "tx_id": f"TXN{tx_id:05d}",
                "timestamp": layer_date.strftime("%Y-%m-%d %H:%M:%S"),
                "sender_id": chain[j],
                "sender_account": acc_map[chain[j]],
                "receiver_id": chain[j + 1],
                "receiver_account": acc_map[chain[j + 1]],
                "amount": round(amount * random.uniform(0.85, 0.98), 2),
                "tx_type": "WIRE_TRANSFER",
                "currency": "INR",
                "is_laundering": 1,
                "pattern": "LAYERING",
                "hour": layer_date.hour
            })
            tx_id += 1

    # 3. ROUND-TRIPPING: money leaves and returns to same entity
    for _ in range(8):
        origin = random.choice(high_risk_custs)
        date = start_date + timedelta(days=random.randint(0, 300))
        amount = round(random.uniform(500000, 2000000), 2)
        intermediaries = random.sample(normal_custs, 2)
        chain = [origin] + intermediaries + [origin]
        for j in range(len(chain) - 1):
            rt_date = date + timedelta(days=j * random.randint(1, 3))
            transactions.append({
                "tx_id": f"TXN{tx_id:05d}",
                "timestamp": rt_date.strftime("%Y-%m-%d %H:%M:%S"),
                "sender_id": chain[j],
                "sender_account": acc_map[chain[j]],
                "receiver_id": chain[j + 1],
                "receiver_account": acc_map[chain[j + 1]],
                "amount": round(amount * random.uniform(0.9, 1.0), 2),
                "tx_type": "TRANSFER",
                "currency": "INR",
                "is_laundering": 1,
                "pattern": "ROUND_TRIPPING",
                "hour": rt_date.hour
            })
            tx_id += 1

    # 4. FAN-IN / FAN-OUT (aggregation then dispersion)
    for _ in range(5):
        hub = random.choice(high_risk_custs)
        date = start_date + timedelta(days=random.randint(0, 300))
        sources = random.sample(normal_custs, random.randint(5, 8))
        targets = random.sample([c for c in normal_custs if c not in sources], random.randint(5, 8))
        for src in sources:
            fi_date = date + timedelta(hours=random.randint(0, 4))
            transactions.append({
                "tx_id": f"TXN{tx_id:05d}",
                "timestamp": fi_date.strftime("%Y-%m-%d %H:%M:%S"),
                "sender_id": src,
                "sender_account": acc_map[src],
                "receiver_id": hub,
                "receiver_account": acc_map[hub],
                "amount": round(random.uniform(50000, 200000), 2),
                "tx_type": "TRANSFER",
                "currency": "INR",
                "is_laundering": 1,
                "pattern": "FAN_IN",
                "hour": fi_date.hour
            })
            tx_id += 1
        for tgt in targets:
            fo_date = date + timedelta(hours=random.randint(6, 12))
            transactions.append({
                "tx_id": f"TXN{tx_id:05d}",
                "timestamp": fo_date.strftime("%Y-%m-%d %H:%M:%S"),
                "sender_id": hub,
                "sender_account": acc_map[hub],
                "receiver_id": tgt,
                "receiver_account": acc_map[tgt],
                "amount": round(random.uniform(50000, 200000), 2),
                "tx_type": "TRANSFER",
                "currency": "INR",
                "is_laundering": 1,
                "pattern": "FAN_OUT",
                "hour": fo_date.hour
            })
            tx_id += 1

    df = pd.DataFrame(transactions)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def get_data():
    customers = generate_customers(30)
    txns = generate_transactions(customers)
    cust_df = pd.DataFrame(customers)
    return cust_df, txns
