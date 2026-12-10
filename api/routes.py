"""API routes for authentication, users, runs history, and ML inference."""

from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from api.auth import extract_bearer_token, get_current_user, require_roles
from api.db import (
    create_session,
    create_user,
    delete_session,
    delete_user,
    get_latest_run,
    get_user_by_username,
    list_runs_history,
    list_users,
    save_run,
    verify_password,
)
from api.ml_service import (
    get_health_info,
    load_model_artifacts,
    preprocess_raw_dataframe,
    read_uploaded_table,
    run_inference,
)

router = APIRouter()


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=40)
    display_name: str = Field(..., min_length=2, max_length=80)
    role: str = Field(..., pattern="^(admin|engineer|director)$")
    password: str = Field(..., min_length=4, max_length=100)


@router.get("/health")
def health() -> dict[str, Any]:
    return get_health_info()


@router.post("/reload-model")
def reload_model(
    _admin: dict[str, Any] = Depends(require_roles("admin")),
) -> dict[str, Any]:
    load_model_artifacts()
    return get_health_info()


@router.post("/api/auth/login")
def login(body: LoginRequest) -> dict[str, Any]:
    user = get_user_by_username(body.username.strip())
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Неверный логин или пароль")
    token = create_session(user["id"])
    return {
        "token": token,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "display_name": user["display_name"],
            "role": user["role"],
        },
    }


@router.post("/api/auth/logout")
def logout(authorization: str | None = Header(default=None)) -> dict[str, str]:
    if authorization:
        try:
            token = extract_bearer_token(authorization)
            delete_session(token)
        except HTTPException:
            pass
    return {"status": "ok"}


@router.get("/api/auth/me")
def me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"user": user}


@router.get("/api/users")
def api_list_users(
    _admin: dict[str, Any] = Depends(require_roles("admin")),
) -> dict[str, Any]:
    return {"users": list_users()}


@router.post("/api/users")
def api_create_user(
    body: CreateUserRequest,
    _admin: dict[str, Any] = Depends(require_roles("admin")),
) -> dict[str, Any]:
    try:
        user = create_user(body.username, body.display_name, body.role, body.password)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Пользователь с логином «{body.username}» уже существует",
        ) from exc
    return {"user": user}


@router.delete("/api/users/{user_id}")
def api_delete_user(
    user_id: int,
    admin: dict[str, Any] = Depends(require_roles("admin")),
) -> dict[str, str]:
    if user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="Нельзя удалить собственную учётную запись")
    deleted = delete_user(user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Пользователь не найден")
    return {"status": "deleted"}


@router.get("/api/runs/latest")
def api_latest_run(
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    latest = get_latest_run()
    return {"run": latest}


@router.get("/api/runs/history")
def api_runs_history(
    _user: dict[str, Any] = Depends(require_roles("admin", "director")),
) -> dict[str, Any]:
    return {"runs": list_runs_history(15)}


@router.post("/predict")
async def predict_file(
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(require_roles("admin", "engineer")),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Файл не передан")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Передан пустой файл")
    try:
        df_raw = read_uploaded_table(file.filename, content)
        X_cls, wells, meta, X_reg, warnings, df_phys = preprocess_raw_dataframe(df_raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать файл: {exc}") from exc

    result = run_inference(X_cls, wells, meta, X_reg, warnings, df_physics=df_phys)
    save_run(file.filename, user["display_name"], result)
    return result


@router.post("/predict-row")
def predict_row(
    payload: dict[str, Any],
    _user: dict[str, Any] = Depends(require_roles("admin", "engineer")),
) -> dict[str, Any]:
    try:
        df_raw = pd.DataFrame([payload])
        X_cls, wells, meta, X_reg, warnings, df_phys = preprocess_raw_dataframe(df_raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = run_inference(X_cls, wells, meta, X_reg, warnings, df_physics=df_phys)
    return result["predictions"][0]
