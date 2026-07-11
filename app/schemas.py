"""Pydantic API request/response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class JobCreate(BaseModel):
    job_type: Literal["dtg_source_comparison", "guided_fit", "single_fit"] = "dtg_source_comparison"
    workbook_version: str | None = None
    sample_name: str | None = None
    filename: str = "upload.txt"
    txt_data: str = Field(min_length=1, description="Complete TA Instruments TRIOS TXT export content.")
    settings: dict[str, Any] = Field(default_factory=dict)


class JobAccepted(BaseModel):
    job_id: str
    status: Literal["queued"]


class JobStatus(BaseModel):
    job_id: str
    job_type: str
    status: Literal["queued", "running", "complete", "failed", "cancelled"]
    created_at: str
    updated_at: str
    error: str | None = None
