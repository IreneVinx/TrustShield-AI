
from pydantic import BaseModel
from typing import Optional

class TransactionRequest(BaseModel):
  Amount: float
  Payment_currency: str
  Received_currency: str
  Sender_bank_location: str
  Receiver_bank_location: str
  Payment_type: str
  Transaction_hour: int
  sender_transaction_count: Optional[int] = 1

class RiskResponse(BaseModel):
  risk_score: float
  decision: str
  fraud_probability: float
  user_type: str
  explanation: dict
