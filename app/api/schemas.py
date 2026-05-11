"""
Pydantic schemas for API request validation and response serialisation.
"""
from pydantic import BaseModel, Field, field_validator
from typing import Literal
from enum import Enum


class ContractType(str, Enum):
    month_to_month = "Month-to-month"
    one_year = "One year"
    two_year = "Two year"


class InternetService(str, Enum):
    dsl = "DSL"
    fiber_optic = "Fiber optic"
    no = "No"


class PaymentMethod(str, Enum):
    electronic_check = "Electronic check"
    mailed_check = "Mailed check"
    bank_transfer = "Bank transfer"
    credit_card = "Credit card"


# ── Request ────────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    """Customer feature vector for churn prediction."""
    tenure: int = Field(..., ge=0, le=120, description="Months as a customer (0–120)")
    monthly_charges: float = Field(..., ge=0, le=500, description="Monthly bill in USD")
    total_charges: float = Field(..., ge=0, description="Total charges to date in USD")
    num_products: int = Field(..., ge=1, le=10, description="Number of products subscribed")
    support_tickets: int = Field(..., ge=0, le=50, description="Support tickets opened in last 12 months")
    avg_session_duration_mins: float = Field(..., ge=0, description="Average session length in minutes")
    contract_type: ContractType = Field(..., description="Contract duration type")
    internet_service: InternetService = Field(..., description="Type of internet service")
    payment_method: PaymentMethod = Field(..., description="Payment method used")

    model_config = {
        "json_schema_extra": {
            "example": {
                "tenure": 12,
                "monthly_charges": 65.50,
                "total_charges": 786.0,
                "num_products": 2,
                "support_tickets": 3,
                "avg_session_duration_mins": 18.5,
                "contract_type": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
            }
        }
    }

    @field_validator("total_charges")
    @classmethod
    def total_must_be_gte_monthly(cls, v, info):
        if "monthly_charges" in info.data and v < info.data["monthly_charges"]:
            raise ValueError("total_charges must be >= monthly_charges")
        return v


# ── Response ───────────────────────────────────────────────────────────────────
class PredictResponse(BaseModel):
    """Churn prediction result."""
    prediction: int = Field(..., description="0 = will not churn, 1 = will churn")
    churn_label: str = Field(..., description="Human-readable prediction label")
    churn_probability: float = Field(..., description="Probability of churn (0.0–1.0)")
    confidence: str = Field(..., description="Confidence band: High / Medium / Low")
    model_version: str = Field(..., description="Model version used for inference")


class HealthResponse(BaseModel):
    """API health check response."""
    status: str
    model_loaded: bool
    model_version: str
    service: str


class TrainResponse(BaseModel):
    """Training trigger response."""
    status: str
    best_model: str
    test_roc_auc: float
    test_f1: float
    message: str
