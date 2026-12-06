"""Convenience entry point: python run.py"""

from __future__ import annotations

import uvicorn

from retrograph.config import get_settings


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "retrograph.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
