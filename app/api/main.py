"""FastAPI main entry point for StudentMind AI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIST = PROJECT_ROOT / "app" / "frontend" / "dist"


def create_app() -> FastAPI:
    app = FastAPI(
        title="StudentMind AI — ML Diagnosis API",
        description=(
            "AI-Based Student Problem Diagnosis and Personalized Learning Support System. "
            "Combines OULAD-trained academic risk prediction with transparent topic-level diagnosis."
        ),
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(router)

    # Serve built single-page React frontend when present
    if (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/", include_in_schema=False, response_model=None)
    def serve_frontend():
        index_file = FRONTEND_DIST / "index.html"
        if index_file.exists():
            return FileResponse(index_file, media_type="text/html")
        return JSONResponse(
            {
                "service": "StudentMind AI ML API",
                "message": "Frontend build not found at app/frontend/dist. Run `npm run build` in app/frontend or visit /docs.",
            }
        )

    return app


app = create_app()
