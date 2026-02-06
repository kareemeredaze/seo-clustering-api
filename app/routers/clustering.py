import os
from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse

from app.config import settings
from app.dependencies import ml_models
from app.models import ClusterJobCreated, ClusterJobStatus
from app.services.task_manager import task_manager
from app.services.file_manager import file_manager
from app.services.clusterer import run_clustering_job

router = APIRouter(prefix="/api/v1")


@router.post("/cluster", response_model=ClusterJobCreated)
async def create_clustering_job(
    file: UploadFile = File(...),
    n_clusters: Optional[int] = Form(default=None),
):
    if not ml_models.is_ready:
        raise HTTPException(503, "ML models are not loaded yet. Try again shortly.")

    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(422, "Le fichier doit etre au format .xlsx ou .xls")

    # Create job
    job_state = task_manager.create_job()
    job_dir = file_manager.create_job_dir(job_state.job_id)
    job_state.output_dir = job_dir

    # Save uploaded file
    excel_path = file_manager.save_upload(job_dir, file)
    job_state.input_file_path = excel_path

    # Check file size
    file_size = os.path.getsize(excel_path)
    max_size = settings.max_upload_size_mb * 1024 * 1024
    if file_size > max_size:
        file_manager.cleanup_job(job_state.job_id)
        task_manager.remove_job(job_state.job_id)
        raise HTTPException(413, f"Fichier trop volumineux ({file_size // (1024*1024)}MB). Maximum: {settings.max_upload_size_mb}MB")

    # Submit background job
    task_manager.submit_job(
        job_state.job_id,
        run_clustering_job,
        excel_path=excel_path,
        output_dir=job_dir,
        ml_models=ml_models,
        n_clusters=n_clusters,
    )

    return ClusterJobCreated(
        job_id=job_state.job_id,
        status="queued",
        status_url=f"/api/v1/cluster/{job_state.job_id}/status",
        message="Job de clustering demarre. Utilisez status_url pour suivre la progression.",
    )


@router.get("/cluster/{job_id}/status", response_model=ClusterJobStatus)
async def get_job_status(job_id: str):
    job = task_manager.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job non trouve")

    return ClusterJobStatus(
        job_id=job.job_id,
        status=job.status,
        current_step=job.current_step,
        progress_pct=job.progress_pct,
        steps_completed=job.steps_completed,
        error=job.error,
        result_summary=job.result_summary,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/cluster/{job_id}/results")
async def download_results(job_id: str):
    job = task_manager.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job non trouve")
    if job.status != "completed":
        raise HTTPException(409, f"Job pas encore termine (status: {job.status})")

    file_path = os.path.join(job.output_dir, "resultats_clustering_seo.xlsx")
    if not os.path.exists(file_path):
        raise HTTPException(500, "Fichier de resultats introuvable")

    return FileResponse(
        file_path,
        filename="resultats_clustering_seo.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@router.get("/cluster/{job_id}/visualization")
async def download_visualization(job_id: str):
    job = task_manager.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job non trouve")
    if job.status != "completed":
        raise HTTPException(409, f"Job pas encore termine (status: {job.status})")

    file_path = os.path.join(job.output_dir, "clusters_visualization.html")
    if not os.path.exists(file_path):
        raise HTTPException(500, "Fichier de visualisation introuvable")

    return FileResponse(
        file_path,
        filename="clusters_visualization.html",
        media_type="text/html",
    )


@router.delete("/cluster/{job_id}")
async def delete_job(job_id: str):
    job = task_manager.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job non trouve")

    # Cancel if still running
    task_manager.cancel_job(job_id)

    # Cleanup files and state
    file_manager.cleanup_job(job_id)
    task_manager.remove_job(job_id)

    return {"message": f"Job {job_id} supprime"}
