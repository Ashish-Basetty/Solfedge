"""FastAPI application entrypoint.

Run locally::

    cd backend
    pip install -e '.[app]'
    # No Demucs weights handy? run the full flow in degraded mode:
    SOLFEDGE_SKIP_SEPARATION=1 uvicorn solfedge.app.main:app --reload

Then POST an audio file to /songs and poll GET /songs/{id} until READY.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .db import init_db
from .routes import songs
from .runtime import get_storage


def create_app() -> FastAPI:
    settings = get_settings()
    settings.files_dir.mkdir(parents=True, exist_ok=True)
    init_db()

    app = FastAPI(title="Solfedge", version="0.1.0")

    # Frontend (Vite dev server) runs on a different origin in development.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(songs.router)

    # Serve stored stems / notes.json so the browser can fetch them by URL.
    app.mount(
        get_storage().url_prefix,
        StaticFiles(directory=str(settings.files_dir)),
        name="files",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
