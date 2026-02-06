from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.dependencies import ml_models
from app.models import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    if not ml_models.is_ready:
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "models_loaded": False,
                "message": "ML models are still loading. Please wait.",
            },
        )
    return HealthResponse(
        status="healthy",
        models_loaded=True,
        message="API is ready to process requests.",
    )
