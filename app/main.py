import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.dependencies import ml_models
from app.services.task_manager import task_manager
from app.services.file_manager import file_manager
from app.routers import health, clustering

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def periodic_cleanup():
    """Background task to clean up old job directories."""
    while True:
        await asyncio.sleep(3600)  # Every hour
        try:
            file_manager.cleanup_old_jobs()
        except Exception as e:
            logger.error(f"Cleanup error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Loading ML models...")
    ml_models.load()
    logger.info("ML models loaded. API is ready.")

    cleanup_task = asyncio.create_task(periodic_cleanup())

    yield

    # Shutdown
    cleanup_task.cancel()
    task_manager.shutdown()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="SEO Keyword Clustering API",
    description="API de clustering semantique de mots-cles SEO avec KMeans",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(clustering.router)
