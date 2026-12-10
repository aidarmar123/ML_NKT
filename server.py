"""Точка входа FastAPI-сервера КоррАналитики."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.db import init_db
from api.ml_service import load_model_artifacts
from api.routes import router

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web" if (ROOT / "web" / "index.html").exists() else ROOT

app = FastAPI(title="КоррАналитика API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    load_model_artifacts()


@app.get("/")
def serve_index() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html не найден")
    return FileResponse(index_file)


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR)), name="web")
