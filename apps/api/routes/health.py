from __future__ import annotations

from fastapi import APIRouter

from src.utils.config import load_app_config

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    config = load_app_config()
    return {
        "status": "ok",
        "service": config.app_name,
        "version": config.version,
    }
