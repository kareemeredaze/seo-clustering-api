import os
import shutil
import time
import logging

from app.config import settings

logger = logging.getLogger(__name__)


class FileManager:
    """Manages temporary directories for clustering jobs."""

    def __init__(self):
        self.jobs_dir = os.path.abspath(settings.temp_dir)
        os.makedirs(self.jobs_dir, exist_ok=True)

    def create_job_dir(self, job_id: str) -> str:
        job_dir = os.path.join(self.jobs_dir, job_id)
        os.makedirs(job_dir, exist_ok=True)
        return job_dir

    def save_upload(self, job_dir: str, upload_file) -> str:
        file_path = os.path.join(job_dir, "input.xlsx")
        with open(file_path, "wb") as f:
            shutil.copyfileobj(upload_file.file, f)
        return file_path

    def get_output_path(self, job_dir: str, filename: str) -> str:
        return os.path.join(job_dir, filename)

    def cleanup_job(self, job_id: str):
        job_dir = os.path.join(self.jobs_dir, job_id)
        if os.path.exists(job_dir):
            shutil.rmtree(job_dir, ignore_errors=True)
            logger.info(f"Cleaned up job directory: {job_id}")

    def cleanup_old_jobs(self, max_age_hours: int = None):
        if max_age_hours is None:
            max_age_hours = settings.job_retention_hours
        cutoff = time.time() - (max_age_hours * 3600)
        if not os.path.exists(self.jobs_dir):
            return
        for name in os.listdir(self.jobs_dir):
            path = os.path.join(self.jobs_dir, name)
            if os.path.isdir(path):
                mtime = os.path.getmtime(path)
                if mtime < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
                    logger.info(f"Cleaned up old job: {name}")


file_manager = FileManager()
