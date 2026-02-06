from datetime import datetime
from typing import Optional, Literal
from pydantic import BaseModel


class ClusterJobCreated(BaseModel):
    job_id: str
    status: str
    status_url: str
    message: str


class ClusterJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed", "cancelled"]
    current_step: Optional[str] = None
    progress_pct: Optional[int] = None
    steps_completed: list[str] = []
    error: Optional[str] = None
    result_summary: Optional[dict] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    message: str
