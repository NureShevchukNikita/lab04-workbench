"""Контракти даних (Pydantic) для мультиагентної системи Planning Poker."""

from typing import Literal
from pydantic import BaseModel, Field

FIBONACCI_SCALE = (1, 2, 3, 5, 8, 13, 21)


class EstimatorOutput(BaseModel):
    role: str = Field(description="Role of the estimator: Backend/AI Dev, QA/Eval, or Security")
    points: int = Field(
        ge=1,
        le=21,
        description="Story points strictly from the Fibonacci sequence: 1, 2, 3, 5, 8, 13, or 21",
    )
    confidence: int = Field(ge=1, le=5, description="Confidence level from 1 (low) to 5 (high)")
    rationale: str = Field(description="Concrete justification of the estimate in 2-4 sentences")
    risks: list[str] = Field(description="1-4 concrete risks, unknowns, or edge cases")
    kb_refs: list[str] = Field(
        description="Wiki-links [[Note#Heading]] from kb_context used in the rationale; empty if none"
    )


class ModeratorVerdict(BaseModel):
    decision: Literal["CONSENSUS", "NEXT_ROUND"] = Field(
        description="CONSENSUS if estimates agree within 1 Fibonacci step; otherwise NEXT_ROUND"
    )
    final_points: int | None = Field(
        default=None,
        description="Agreed Fibonacci estimate (1, 2, 3, 5, 8, 13, or 21) if CONSENSUS; else null",
    )
    summary: str = Field(description="Short summary of agreement or main reasons for divergence")
    comments: list[str] = Field(
        description="0-5 specific questions or disagreements for estimators to reconsider"
    )
