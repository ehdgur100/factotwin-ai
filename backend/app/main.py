"""FactoTwin AI FastAPI 애플리케이션 팩토리."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import FRONTEND_DIST_DIR
from app.services.pdm_service import PdmService
from app.services.twin_service import TwinService


def create_app(*, dist_dir: Path | None = None) -> FastAPI:
    app = FastAPI(
        title="FactoTwin AI API",
        description="제조 예지보전(NASA C-MAPSS·AI4I) 및 MuJoCo 피지컬 AI 제어·안전 필터 플랫폼",
        version="0.1.0",
    )
    app.state.pdm_service = PdmService()
    app.state.twin_service = TwinService()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)

    static_root = dist_dir or FRONTEND_DIST_DIR
    assets_dir = static_root / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    index_file = static_root / "index.html"

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API endpoint not found")
        if static_root.exists():
            candidate = (static_root / full_path).resolve()
            if full_path and candidate.is_file() and static_root.resolve() in candidate.parents:
                return FileResponse(candidate)
            if index_file.is_file():
                return FileResponse(index_file)
        return {
            "service": "factotwin-ai",
            "message": "Backend running. Build frontend/dist to view the dashboard.",
        }

    return app


app = create_app()
