
import joblib
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import  CORSMiddleware
import os

BASE = "/content/api/artifacts"

model    = joblib.load(f"{BASE}/model.pkl")
scaler   = joblib.load(f"{BASE}/scaler.pkl")
encoders = joblib.load(f"{BASE}/encoders.pkl")

with open(f"{BASE}/metadata.json") as f:
  meta = json.load(f)

FEATURE_COLS         = meta["feature_columns"]
NEW_USER_THRESHOLD   = meta["NEW_USER_THRESHOLD"]
BLOCK_NEW            = meta["block_threshold_new"]
BLOCK_EXIST          = meta["block_threshold_existing"]
FLAG_NEW             = meta["flag_threshold_new"]
FLAG_EXIST           = meta["flag_threshold_existing"]
GLOBAL_AVG           = meta["user_avg_amount_median"]

from schemas import TransactionRequest, RiskResponse

app = FastAPI(
  title="Real-Time Fraud Shield API",
  description="AML fraud detection engine for unbanked users - SAML-D dataset",
  version="1.0.0"
)

app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_methods=["*"],
  allow_headers=["*"],
)

@app.get("/")
def root():
  return {
    "service": "Real-Time Fraud Shield",
    "status": "online",
    "endpoints": ["/predict", "/health", "/docs"]
  }

@app.get("/health")
def health():
    return {"status": "healthy", "model": "LightGBM + SMOTE", "features": len(FEATURE_COLS)}

@app.post("/predict", response_model=RiskResponse)
def predict(tx: TransactionRequest):

    # --- user type ---
    user_type   = 1 if tx.sender_transaction_count <= NEW_USER_THRESHOLD else 0
    user_avg   = GLOBAL_AVG
    amount_dev = tx.Amount / (user_avg + 1)

    # --- geo features ---
    cross_border = int(tx.Sender_bank_location != tx.Receiver_bank_location)
    geo_pair = f"{tx.Sender_bank_location}_{tx.Receiver_bank_location}"
    high_risk = int(tx.Receiver_bank_location in [
      "Pakistan", "Nigeria", "Albania", "Morocco", "Turkey"
    ])

    # --- build raw feature row ---
    row = {
      "Amount":                   tx.Amount,
      "Payment_currency":         tx.Payment_currency,
      "Received_currency":        tx.Received_currency,
      "Sender_bank_location":     tx.Sender_bank_location,
      "Receiver_bank_location":   tx.Receiver_bank_location,
      "Payment_type":             tx.Payment_type,
      "Transaction_hour":         tx.Transaction_hour,
      "Txn_count_1h":             1.0,
      "Cross_border":             cross_border,
      "Geo_pair":                 geo_pair,
      "High_risk_destination":    high_risk,
      "User_txn_account":         tx.sender_transaction_count,
      "User_type":                user_type,
      "User_avg_amount":          user_avg,
      "Amount_deviation":         amount_dev,
      "Pair_transaction_count":   1.0,
    }

    df_row = pd.DataFrame([row])

    # --- encode categoricals ---
    cat_cols = ["Payment_currency", "Received_currency",
                "Sender_bank_location", "Receiver_bank_location",
                "Payment_type", "Geo_pair"]

    for col in cat_cols:
      if col in encoders:
        df_row[[col]] = encoders[col].transform(df_row[[col]])

    # --- align feature order ---
    df_row = df_row[FEATURE_COLS]

    # --- scale ---
    df_scaled = scaler.transform(df_row)

    # --- predict ---
    fraud_prob = float(model.predict_proba(df_scaled)[0][1])
    risk_score = round(fraud_prob * 100, 2)

    # --- decision logic ---
    b_thresh = BLOCK_NEW  if user_type == 1 else BLOCK_EXIST
    f_thresh = FLAG_NEW   if user_type == 1 else FLAG_EXIST

    if risk_score >= b_thresh:
      decision = "Block"
    elif risk_score >= f_thresh:
      decision = "Flag"
    else:
      decision = "Approve"

    # --- explanation ---
    explanation = {
      "user_type":          "New user"   if user_type == 1 else "Existing user",
      "cross_border":       bool(cross_border),
      "high_risk_dest":     bool(high_risk),
      "amount_deviation":   round(amount_dev, 4),
      "block_threshold":    b_thresh,
      "flag_threshold":     f_thresh,
    }

    return RiskResponse(
      risk_score       = risk_score,
      decision         = decision,
      fraud_probability = round(fraud_prob, 6),
      user_type         = "new_user" if user_type == 1 else "existing_user",
      explanation       = explanation
    )
