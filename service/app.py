"""Mnemosyne FastAPI application."""

from __future__ import annotations

import contextlib

from fastapi import FastAPI

from service.api.routes import router


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # Create tables on startup for dev convenience (prod uses alembic migrations).
    from service.db.session import init_db
    try:
        await init_db()
    except Exception as e:  # don't hard-crash if DB is down; surface on first request
        app.state.db_init_error = str(e)
    yield


app = FastAPI(title="Mnemosyne", version="0.1.0", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
async def health():
    return {"ok": True, "service": "mnemosyne"}
