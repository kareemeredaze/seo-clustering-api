from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    max_upload_size_mb: int = 50
    job_retention_hours: int = 24
    temp_dir: str = "jobs_data"

    max_concurrent_jobs: int = 2

    cors_origins: str = "*"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
