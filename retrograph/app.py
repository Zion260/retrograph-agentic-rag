from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .config import BASE_DIR, get_settings
from .seed import seed_if_empty
from .services.chat import ChatService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("retrograph")
FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    seeded = seed_if_empty()
    logger.info(
        "Database ready (%s)%s",
        settings.database_path,
        " – seeded demo data" if seeded else "",
    )
    app.state.chat_service = ChatService(settings)
    stats = app.state.chat_service.retriever.stats()
    logger.info(
        "Retrieval index ready: %(documents)s docs / %(sections)s sections / %(chunks)s chunks",
        stats,
    )
    logger.info("Agent mode: %s", settings.mode_label)
    yield


app = FastAPI(
    title="RetroGraph · 电商 Agentic RAG 智能客服",
    description="LangGraph + Hybrid RAG + SQLite business tools，支持 SSE 流式对话。",
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
origins = ["*"] if settings.cors_origins.strip() == "*" else [
    origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"message": "Frontend not built", "docs": "/docs"})
    return FileResponse(index_file)


@app.get("/favicon.svg", include_in_schema=False)
async def favicon():
    file = FRONTEND_DIR / "favicon.svg"
    if file.exists():
        return FileResponse(file, media_type="image/svg+xml")
    return JSONResponse({}, status_code=404)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "服务器内部错误", "type": exc.__class__.__name__},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "retrograph.app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
