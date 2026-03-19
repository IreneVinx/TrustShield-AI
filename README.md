# TrustShield-AI
### Real-Time Fraud Protection for the Unbanked / Digital Wallets

> SDG 8: Decent Work and Economic Growth - Machine Learning Track (Fraud & Anomaly Detection)

---

## Overview
An AI-powered fraud detection system that protects unbanked digital wallet users by analyzing behavior patterns and scoring transactions in real-time.

## Features
- Behavioral Profiling     :velocity, amount deviation, user type detection
- Real-Time Risk Scoring   : Approve / Flag / Block in under 15ms
- Imbalanced Class Handling: SMOTE + LightGBM + class_weight balanced
- Contextual Signals       : geo risk, cross-border detection, high-risk jurisdictions
- Privacy-first            : account identifiers dropped before modelling
- Adaptive Thresholds      : stricter for new/unbanked users

## Model Performance
|           Metric          |           Value            |
|---------------------------|----------------------------|
| Dataset                   | SAML-D (1.5M transactions) |
| Model                     | LightGBM + SMOTE           |
| AUCPR                     | 0.2229                     |
| False alarm rate          | 0.026%                     |
| Best iteration            | 79 / 500                   |
| Fraud ratio (after SMOTE) | 9.09%                      |

## Repository Structure
```
TrustShield-AI/
├── notebook/
│   └── TrustShield_AI.ipynb    # full ML pipeline
├── api/
│   ├── main.py                 # FastAPI app
│   ├── schemas.py              # request/response models
│   ├── requirements.txt        # dependencies
│   └── artifacts/
│       ├── model.pkl           # trained LightGBM model
│       ├── scaler.pkl          # StandardScaler
│       ├── encoders.pkl        # OrdinalEncoders
│       └── metadata.json       # thresholds and config
└── dashboard/
    └── index.html              # interactive demo UI
```

## Quick Start

### 1. Run the API (Google Colab)
Open `notebook/TrustShield_AI.ipynb` in Google Colab and run all cells.
The API will be available at your ngrok URL.

### 2. Open the Dashboard
Open `dashboard/index.html` in any browser.
Enter your ngrok API URL and click Connect.

### 3. Test the API directly
```bash
curl -X POST "https://your-ngrok-url/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Amount": 9800,
    "Payment_currency": "USD",
    "Received_currency": "PKR",
    "Sender_bank_location": "United States",
    "Receiver_bank_location": "Pakistan",
    "Payment_type": "Wire",
    "Transaction_hour": 3,
    "sender_transaction_count": 1
  }'
```

## Decision Logic
| Decision |                 Condition                 |             Action              |
|----------|-------------------------------------------|---------------------------------|
| Approve  | Score < flag threshold                    | Transaction proceeds normally   |
| Flag     | Flag threshold <= Score < block threshold | Queued for human review         |
| Block    | Score >= block threshold                  | Transaction blocked immediately |

## Threshold Calibration
| Threshold | Value |              Basis             |
|-----------|-------|--------------------------------|
| Flag      | 83.80 | p95 of test score distribution |
| Block     | 87.91 | p97 of test score distribution |

New users (<=3 transactions) receive stricter evaluation as they have no behavioural baseline — directly addressing SDG 8.10 financial inclusion for unbanked populations.

## Tech Stack
- Model   : LightGBM, SMOTE, scikit-learn
- API     : FastAPI, uvicorn, pyngrok
- Dataset : SAML-D (Synthetic AML Dataset)
- Notebook: Google Colab
