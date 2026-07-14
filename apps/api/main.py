from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.routes.health import router as health_router
from apps.api.routes.videos import router as videos_router
from src.utils.config import load_app_config

config = load_app_config()

app = FastAPI(
    title=config.app_name,
    version=config.version,
    description="Local-first industrial video analytics API for worker-level PPE profiling.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(videos_router)
