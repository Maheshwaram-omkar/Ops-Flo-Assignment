"""
models.py
---------
Pydantic data models for Task 1: Intelligent Maintenance Agent.

Why Pydantic?
- LLMs return free-form text that can occasionally contain typos, extra text,
  or invented values (like priority="Urgent" instead of "High").
- Pydantic enforces our exact schema at runtime and immediately rejects any
  invalid category, invalid priority, or empty complaint before it can enter
  the SQLite database.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


# Allowed enum-like literal types required by the OpsFlo specification
ComplaintCategory = Literal["Electrical", "Mechanical", "Sensor", "Unknown"]
PriorityLevel = Literal["Low", "Medium", "High"]

# Helpful tuples for UI dropdowns, SQL constraints, and validation messages
ALLOWED_CATEGORIES: tuple[str, ...] = ("Electrical", "Mechanical", "Sensor", "Unknown")
ALLOWED_PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High")


class ComplaintInput(BaseModel):
    """Validates raw user complaint input before sending it to the LLM."""

    complaint: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Natural-language description of the equipment issue.",
    )

    @field_validator("complaint", mode="before")
    @classmethod
    def strip_and_check_blank(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Complaint must be a text string.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Complaint cannot be empty or whitespace only.")
        return cleaned


class MaintenanceClassification(BaseModel):
    """
    Validated structured output produced by the maintenance classifier.

    Required fields from the OpsFlo assignment:
        - complaint
        - category (Electrical | Mechanical | Sensor | Unknown)
        - priority (Low | Medium | High)

    Optional helpful fields for explainability:
        - reason: Short explanation of why this category and priority were chosen.
        - recommended_action: Suggested immediate next step for technicians.
    """

    complaint: str = Field(..., min_length=1, description="Original complaint text.")
    category: ComplaintCategory = Field(
        ...,
        description="Issue category: Electrical, Mechanical, Sensor, or Unknown.",
    )
    priority: PriorityLevel = Field(
        ...,
        description="Urgency level: Low, Medium, or High.",
    )
    reason: Optional[str] = Field(
        default=None,
        description="Brief justification considering safety, downtime, impact, and severity.",
    )
    recommended_action: Optional[str] = Field(
        default=None,
        description="Recommended immediate maintenance or safety action.",
    )

    @field_validator("complaint", mode="before")
    @classmethod
    def validate_complaint(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Complaint text must be a non-empty string.")
        return value.strip()

    @field_validator("category", mode="before")
    @classmethod
    def validate_strict_category(cls, value: object) -> str:
        """Strictly reject anything not in ALLOWED_CATEGORIES (case-sensitive)."""
        if not isinstance(value, str) or value not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Invalid category {value!r}. Allowed values are: {', '.join(ALLOWED_CATEGORIES)}."
            )
        return value

    @field_validator("priority", mode="before")
    @classmethod
    def validate_strict_priority(cls, value: object) -> str:
        """Strictly reject anything not in ALLOWED_PRIORITIES (case-sensitive)."""
        if not isinstance(value, str) or value not in ALLOWED_PRIORITIES:
            raise ValueError(
                f"Invalid priority {value!r}. Allowed values are: {', '.join(ALLOWED_PRIORITIES)}."
            )
        return value

    def to_required_json(self) -> dict[str, str]:
        """Return the minimal required JSON structure specified in the assignment."""
        return {
            "complaint": self.complaint,
            "category": self.category,
            "priority": self.priority,
        }

    def to_full_dict(self) -> dict[str, Optional[str]]:
        """Return the complete structured dictionary including explanation fields."""
        data: dict[str, Optional[str]] = {
            "complaint": self.complaint,
            "category": self.category,
            "priority": self.priority,
        }
        if self.reason:
            data["reason"] = self.reason
        if self.recommended_action:
            data["recommended_action"] = self.recommended_action
        return data


class ComplaintRecord(BaseModel):
    """Represents a row stored in the SQLite maintenance_complaints table."""

    id: int
    complaint: str
    category: ComplaintCategory
    priority: PriorityLevel
    created_at: str
