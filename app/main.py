"""FastAPI entrypoint for the TGA mass-balance computation bridge."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status

from .auth import require_api_key
from .jobs import JobManager
from .schemas import JobAccepted, JobCreate, JobStatus
from .store import create_job_store

load_dotenv()

app = FastAPI(
    title="TGA Mass-Balance API",
    version="1.0.0",
    description="Signal processing and nonlinear mass-balance fitting for TRIOS TGA exports.",
)
store = create_job_store()
manager = JobManager(store)


@app.get("/health")
def health() -> dict[str, str]:
    """Public liveness endpoint; does not reveal secret or job information."""
    return {
        "status": "ok",
        "service": "tga-mass-balance-api",
        "worker_mode": os.getenv("TGA_WORKER_MODE", "web"),
        "storage": "redis" if os.getenv("REDIS_URL") else "memory",
    }


def _require_web_mode() -> None:
    if os.getenv("TGA_WORKER_MODE", "web").lower() != "web":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="This build supports TGA_WORKER_MODE=web. Worker/queue mode is optional future functionality.",
        )


@app.post("/jobs", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(require_api_key)])
def create_job(request: JobCreate) -> JobAccepted:
    _require_web_mode()
    job_id = manager.submit(request)
    return JobAccepted(job_id=job_id, status="queued")


def _job_or_404(job_id: str) -> dict:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job


@app.get("/jobs/{job_id}", response_model=JobStatus, dependencies=[Depends(require_api_key)])
def get_job(job_id: str) -> JobStatus:
    return JobStatus.model_validate(_job_or_404(job_id))


@app.get("/jobs/{job_id}/results", dependencies=[Depends(require_api_key)])
def get_results(job_id: str) -> dict:
    job = _job_or_404(job_id)
    if job["status"] != "complete":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"status": job["status"], "error": job.get("error")},
        )
    return job["result"]


@app.post("/jobs/{job_id}/cancel", response_model=JobStatus, dependencies=[Depends(require_api_key)])
def cancel_job(job_id: str) -> JobStatus:
    job = manager.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return JobStatus.model_validate(job)
