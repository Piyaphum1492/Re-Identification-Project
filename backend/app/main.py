from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from backend.app.api.router import api_router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.database.session import ensure_database_directory


settings = get_settings()
configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_database_directory()
    logger.info("Starting %s (%s)", settings.app_name, settings.app_env)
    yield
    logger.info("Stopped %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description="Privacy-conscious video analytics foundation for authorized media.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(api_router, prefix=settings.api_v1_prefix)


@app.get("/", tags=["service"], summary="Service information")
def root() -> dict[str, str]:
    return {"name": settings.app_name, "status": "running", "docs": "/docs"}
