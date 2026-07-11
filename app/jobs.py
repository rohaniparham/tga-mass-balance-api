"""Web-process job execution using a bounded thread pool."""

from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from tga.compare import run_dtg_source_comparison
from tga.guided import run_guided_fit
from tga.parser import parse_trios_txt

from .schemas import JobCreate
from .store import JobStore


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    def __init__(self, store: JobStore, max_workers: int | None = None) -> None:
        self.store = store
        self.executor = ThreadPoolExecutor(max_workers=max_workers or int(os.getenv("TGA_WEB_THREADS", "2")))
        self.futures: dict[str, Future[Any]] = {}
        self.lock = threading.RLock()

    def submit(self, request: JobCreate) -> str:
        job_id = uuid.uuid4().hex
        now = utc_now()
        self.store.put(
            job_id,
            {
                "job_id": job_id,
                "job_type": request.job_type,
                "status": "queued",
                "created_at": now,
                "updated_at": now,
                "error": None,
                "cancel_requested": False,
                "result": None,
            },
        )
        future = self.executor.submit(self._run, job_id, request)
        with self.lock:
            self.futures[job_id] = future
        return job_id

    def _cancelled(self, job_id: str) -> bool:
        job = self.store.get(job_id)
        return job is None or bool(job.get("cancel_requested")) or job.get("status") == "cancelled"

    def _run(self, job_id: str, request: JobCreate) -> None:
        if self._cancelled(job_id):
            return
        self.store.update(job_id, status="running", updated_at=utc_now())
        try:
            if request.job_type == "single_fit":
                raise NotImplementedError(
                    f"job_type='{request.job_type}' is reserved for future support; use 'dtg_source_comparison' or 'guided_fit'."
                )
            parsed = parse_trios_txt(
                request.txt_data,
                request.filename,
                max_rows=int(os.getenv("MAX_ROWS", "60000")),
            )
            if request.sample_name:
                parsed.metadata["sample_name"] = request.sample_name
            settings = dict(request.settings)
            if request.workbook_version:
                settings["workbook_version"] = request.workbook_version
            if request.job_type == "guided_fit":
                result = run_guided_fit(parsed, settings, lambda: self._cancelled(job_id))
            else:
                result = run_dtg_source_comparison(parsed, settings, lambda: self._cancelled(job_id))
            if self._cancelled(job_id):
                self.store.update(job_id, status="cancelled", updated_at=utc_now(), result=None)
                return
            result = {"job_id": job_id, "status": "complete", **result}
            self.store.update(job_id, status="complete", updated_at=utc_now(), result=result)
        except Exception as exc:  # preserve job diagnostics rather than losing the background exception
            if self._cancelled(job_id):
                self.store.update(job_id, status="cancelled", updated_at=utc_now(), result=None)
            else:
                self.store.update(job_id, status="failed", updated_at=utc_now(), error=str(exc), result=None)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        job = self.store.get(job_id)
        if job is None:
            return None
        if job["status"] in {"complete", "failed", "cancelled"}:
            return job
        with self.lock:
            future = self.futures.get(job_id)
            if future:
                future.cancel()
        return self.store.update(
            job_id,
            status="cancelled",
            cancel_requested=True,
            updated_at=utc_now(),
            result=None,
        )
