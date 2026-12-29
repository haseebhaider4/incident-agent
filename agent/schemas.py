"""Typed data that moves through the agent. The LLM must answer in these shapes."""
from typing import Literal

from pydantic import BaseModel, Field

Action = Literal[
    "rollback_deploy",
    "scale_up",
    "increase_memory",
    "renew_certificate",
    "clean_disk",
    "fix_config",
    "reset_checkpoint",
    "rerun_job",
    "none",
]


class Alert(BaseModel):
    service: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=4000)


class Triage(BaseModel):
    """First quick decision: is this alert worth investigating?"""

    severity: Literal["low", "medium", "high", "critical"]
    needs_investigation: bool = Field(description="False only if the alert is clearly noise")
    reason: str = Field(description="One short sentence")


class Diagnosis(BaseModel):
    """The agent's conclusion after looking at the evidence."""

    root_cause: str = Field(description="What went wrong, in one or two sentences")
    evidence: list[str] = Field(description="Log lines, metrics or deploys supporting this")
    action: Action = Field(description="The fix to propose. Use 'none' if the evidence is weak")
    confidence: Literal["low", "medium", "high"]
