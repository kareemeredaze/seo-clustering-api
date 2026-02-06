import uuid
import shutil
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional

from app.config import settings

logger = logging.getLogger(__name__)


class CancelledException(Exception):
    pass


class JobState:
    """Mutable state object shared between API and worker thread."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.status: str = "queued"
        self.current_step: Optional[str] = None
        self.progress_pct: int = 0
        self.steps_completed: list[str] = []
        self.error: Optional[str] = None
        self.result_summary: Optional[dict] = None
        self.created_at: datetime = datetime.utcnow()
        self.completed_at: Optional[datetime] = None
        self.input_file_path: Optional[str] = None
        self.output_dir: Optional[str] = None
        self.cancel_requested: bool = False


class TaskManager:
    """Manages background clustering jobs with a thread pool."""

    def __init__(self):
        self.jobs: Dict[str, JobState] = {}
        self.executor = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs
        )

    def create_job(self) -> JobState:
        job_id = str(uuid.uuid4())
        state = JobState(job_id)
        self.jobs[job_id] = state
        return state

    def submit_job(self, job_id: str, fn, *args, **kwargs):
        state = self.jobs[job_id]
        future = self.executor.submit(fn, state, *args, **kwargs)
        future.add_done_callback(lambda f: self._on_complete(job_id, f))

    def _on_complete(self, job_id: str, future):
        state = self.jobs.get(job_id)
        if state is None:
            return
        exc = future.exception()
        if exc:
            if not isinstance(exc, CancelledException):
                state.status = "failed"
                state.error = str(exc)
                logger.exception(f"Job {job_id} failed: {exc}")
        state.completed_at = datetime.utcnow()

    def get_job(self, job_id: str) -> Optional[JobState]:
        return self.jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        state = self.jobs.get(job_id)
        if state and state.status in ("queued", "processing"):
            state.cancel_requested = True
            return True
        return False

    def remove_job(self, job_id: str):
        self.jobs.pop(job_id, None)

    def shutdown(self):
        self.executor.shutdown(wait=False)


task_manager = TaskManager()
