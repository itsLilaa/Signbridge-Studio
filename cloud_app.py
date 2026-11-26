import os
import sqlite3
import hashlib
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from app import app
from fastapi.responses import JSONResponse

LIMITS = {"/api/translate": (10, 100),
          "/api/transcribe": (10, 100)}

DATA = Path("/data")
in_flight = 0

@app.middleware("http")
async def usage_guard(request, call_next):
    global in_flight
    path = request.url.path.rstrip("/")

    if request.method != "POST" or path not in LIMITS:
        return await call_next(request)

    if in_flight >= 2:
        return JSONResponse(
            {"detail": "Demo busy. Please try again shortly."},
            status_code=429)

    daily, total = LIMITS[path]
    ip = request.headers.get("x-real-ip", "unknown")
    visitor = hashlib.sha256(ip.encode()).hexdigest()
    day = datetime.now(timezone.utc).date().isoformat()

    total_key = path + ":total"
    daily_key = path + ":" + day + ":" + visitor

    try:
        if os.getenv("RAILWAY_VOLUME_MOUNT_PATH") != "/data":
            raise RuntimeError("Missing persistent storage")

        with closing(sqlite3.connect(DATA / "public_quota.sqlite3", timeout=5)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS counts (key TEXT PRIMARY KEY, n INTEGER)")

                for key, limit in [(total_key, total), (daily_key, daily)]:
                    row = db.execute("SELECT n FROM counts WHERE key=?", (key,)).fetchone()
                    if row and row[0] >= limit:
                        return JSONResponse(
                            {"detail": "Demo usage limit reached."},
                            status_code=429)

                for key in [total_key, daily_key]:
                    db.execute("INSERT INTO counts VALUES (?,1) ON CONFLICT(key) DO UPDATE SET n=n+1", (key,))

    except (OSError, sqlite3.Error, RuntimeError):
        return JSONResponse(
            {"detail": "Usage protection temporarily unavailable."},
            status_code=503)

    in_flight += 1
    try:
        return await call_next(request)
    finally:
        in_flight -= 1
