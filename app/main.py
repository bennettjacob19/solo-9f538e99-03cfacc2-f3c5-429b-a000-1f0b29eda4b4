"""FastAPI application: training batch loading service.

Endpoints (interactive docs at GET /docs):

  POST /sessions                 submit seed + batch size, get a session
  GET  /sessions                 list sessions and their progress
  GET  /sessions/{id}            session detail
  GET  /sessions/{id}/batches/next
                                 fetch the next unconfirmed batch (blocks
                                 until prepared; later batches wait behind it)
  POST /sessions/{id}/confirm    confirm a batch after the checkpoint is
                                 written (duplicates never skip a batch)
  POST /sessions/{id}/losses     report losses for one whole confirmed batch
  GET  /sessions/{id}/losses     list reported losses of a batch
  POST /sessions/{id}/addon      start an add-on session: pick the K
                                 highest-loss images of the source session
  GET  /sessions/{id}/losses/{batch_idx}
                                 read the stored losses of one batch
  GET  /sessions/{id}/debug      inspect worker/prefetch state
  GET  /health                   liveness probe
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .addon import RequestError
from .batching import BadImageError
from .db import Store
from .prefetch import ManifestMismatchError, PrefetchManager

IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "/data/samples"))
DB_PATH = Path(os.environ.get("DB_PATH", "/data/progress.db"))
# Test-only hook: seconds of artificial work per batch build.
BUILD_DELAY = float(os.environ.get("BUILD_DELAY", "0"))


class SessionCreate(BaseModel):
    seed: int = Field(..., description="Random seed; fixes shuffle order and crop boxes")
    batch_size: int = Field(..., gt=0, description="Number of images per batch")


class BatchItemOut(BaseModel):
    filename: str
    width: int
    height: int
    crop_left: int
    crop_top: int
    crop_size: int
    sha256: str
    content_type: str
    # Base64 keeps the JSON contract self-contained; training side decodes it.
    png_base64: str


class BatchOut(BaseModel):
    session_id: str
    batch_idx: int
    next_batch: int
    total_batches: int
    items: list[BatchItemOut]
    batch_sha256: str


class ConfirmIn(BaseModel):
    batch_idx: int = Field(..., ge=0)


class ConfirmOut(BaseModel):
    session_id: str
    batch_idx: int
    status: str  # ok | duplicate | gap
    next_batch: int
    total_batches: int
    detail: str


class LossReportIn(BaseModel):
    batch_idx: int = Field(..., ge=0, description="Confirmed batch index")
    # Typed as ``object`` so booleans/strings are not coerced by pydantic;
    # the manager validates the values strictly (numbers, finite, >= 0).
    losses: list[object] = Field(
        ...,
        description=(
            "One finite, non-negative loss per image, in the order the batch "
            "delivered them. Must match the batch's image count exactly; a "
            "valid report replaces all previous losses of the batch."
        ),
    )


class LossReportOut(BaseModel):
    session_id: str
    batch_idx: int
    image_count: int
    replaced_existing_report: bool
    losses: list[float]
    images: list[str]
    detail: str


class AddonCreateIn(BaseModel):
    k: int = Field(
        ...,
        gt=0,
        description=(
            "Number of original images to re-train: the K highest reported "
            "losses, ties broken by filename ascending."
        ),
    )


class SessionInfoOut(BaseModel):
    session_id: str
    kind: str  # original | addon
    seed: int
    batch_size: int
    next_batch: int
    total_batches: int
    manifest: str
    source_session_id: str | None = None
    selected_images: list[str] | None = None


manager: PrefetchManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager
    store = Store(DB_PATH)
    manager = PrefetchManager(store, IMAGE_DIR, build_delay=BUILD_DELAY)
    try:
        manager.restore()
    except ManifestMismatchError as exc:
        # Refuse to start: rebuilding against a changed image set would
        # silently break the byte-identical resume guarantee.
        store.close()
        raise RuntimeError(
            f"{exc} — restore the original sample set or start with a fresh "
            f"DB_PATH (database: {DB_PATH})"
        ) from exc
    yield
    manager.shutdown()
    store.close()


app = FastAPI(
    title="Training Batch Loading Service",
    version="1.0.0",
    description=(
        "Deterministic, checkpoint-aware batch delivery. Submit a seed and "
        "batch size, fetch shuffled/random-cropped batches, and confirm each "
        "batch after writing the checkpoint. Progress survives restarts."
    ),
    lifespan=lifespan,
)


def _mgr() -> PrefetchManager:
    assert manager is not None
    return manager


def _request_error(exc: RequestError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status,
        content={"detail": exc.detail, "code": exc.code},
    )


def _session_payload(meta) -> dict:
    return SessionInfoOut(
        session_id=meta.session_id,
        kind=meta.kind,
        seed=meta.seed,
        batch_size=meta.batch_size,
        next_batch=meta.next_batch,
        total_batches=meta.total,
        manifest=meta.manifest,
        source_session_id=meta.source_session_id,
        selected_images=meta.selected_images,
    ).model_dump()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "image_dir": str(IMAGE_DIR), "db": str(DB_PATH)}


@app.post("/sessions", status_code=201)
def create_session(body: SessionCreate) -> dict:
    if not IMAGE_DIR.is_dir():
        raise HTTPException(500, f"image directory not found: {IMAGE_DIR}")
    meta, created = _mgr().get_or_create_session(body.seed, body.batch_size)
    return {**_session_payload(meta), "created": created}


@app.get("/sessions")
def list_sessions() -> dict:
    metas = _mgr().list_sessions()
    return {"sessions": [_session_payload(m) for m in metas]}


@app.get("/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    meta = _mgr().get_meta(session_id)
    if meta is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    return _session_payload(meta)


@app.get("/sessions/{session_id}/batches/next")
def next_batch(session_id: str) -> BatchOut:
    mgr = _mgr()
    if mgr.get_meta(session_id) is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    try:
        result = mgr.get_next_batch(session_id)
    except StopIteration:
        raise HTTPException(409, "all batches confirmed")
    except BadImageError as exc:
        # Cursor is untouched; the same batch is retried on the next call.
        return JSONResponse(
            status_code=422,
            content={
                "detail": "one or more images could not be decoded; fix the "
                "files and retry this batch (no progress was consumed)",
                "bad_images": exc.filenames,
                "session_id": session_id,
            },
        )
    meta = mgr.get_meta(session_id)
    import base64

    items = [
        BatchItemOut(
            filename=item.filename,
            width=item.width,
            height=item.height,
            crop_left=item.left,
            crop_top=item.top,
            crop_size=224,
            sha256=item.sha256,
            content_type="image/png",
            png_base64=base64.b64encode(item.png_bytes).decode("ascii"),
        )
        for item in result.items
    ]
    return BatchOut(
        session_id=session_id,
        batch_idx=result.batch_idx,
        next_batch=meta.next_batch,
        total_batches=meta.total,
        items=items,
        batch_sha256=result.sha256,
    )


@app.post("/sessions/{session_id}/confirm")
def confirm_batch(session_id: str, body: ConfirmIn) -> ConfirmOut:
    status, new_next = _mgr().confirm(session_id, body.batch_idx)
    meta = _mgr().get_meta(session_id)
    if status == "unknown":
        raise HTTPException(404, f"unknown session: {session_id}")
    details = {
        "ok": "batch confirmed and cursor advanced",
        "duplicate": "batch was already confirmed; cursor unchanged (no skip)",
        "gap": (
            f"batch {body.batch_idx} is not the next unconfirmed batch; "
            "confirmations may not skip batches"
        ),
    }
    http_status = 200 if status == "ok" else 409
    return JSONResponse(
        status_code=http_status,
        content=ConfirmOut(
            session_id=session_id,
            batch_idx=body.batch_idx,
            status=status,
            next_batch=new_next,
            total_batches=meta.total,
            detail=details[status],
        ).model_dump(),
    )


@app.get("/sessions/{session_id}/losses/{batch_idx}")
def get_losses(session_id: str, batch_idx: int) -> dict:
    mgr = _mgr()
    if mgr.get_meta(session_id) is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    report = mgr.get_loss_report(session_id, batch_idx)
    if report is None:
        raise HTTPException(404, f"no losses reported for batch {batch_idx}")
    losses, images = report
    return {
        "session_id": session_id,
        "batch_idx": batch_idx,
        "image_count": len(images),
        "losses": losses,
        "images": images,
        "order": "generation order (same as the delivered batch items)",
    }


@app.post("/sessions/{session_id}/losses")
def report_losses(session_id: str, body: LossReportIn) -> JSONResponse:
    mgr = _mgr()
    try:
        had_report = mgr.get_losses(session_id, body.batch_idx) is not None
        image_count = mgr.report_batch_losses(session_id, body.batch_idx, body.losses)
    except KeyError:
        raise HTTPException(404, f"unknown session: {session_id}")
    except RequestError as exc:
        return _request_error(exc)
    report = mgr.get_loss_report(session_id, body.batch_idx)
    images = [] if report is None else report[1]
    stored = [] if report is None else report[0]
    return JSONResponse(
        status_code=200,
        content=LossReportOut(
            session_id=session_id,
            batch_idx=body.batch_idx,
            image_count=image_count,
            replaced_existing_report=had_report,
            losses=stored,
            images=images,
            detail="batch losses stored; previous values replaced atomically",
        ).model_dump(),
    )


@app.post("/sessions/{session_id}/addon")
def create_addon(session_id: str, body: AddonCreateIn) -> JSONResponse:
    mgr = _mgr()
    try:
        meta, created = mgr.create_addon_session(session_id, body.k)
    except KeyError:
        raise HTTPException(404, f"unknown session: {session_id}")
    except RequestError as exc:
        return _request_error(exc)
    return JSONResponse(
        status_code=201,
        content={
            **_session_payload(meta),
            "created": created,
            "k": body.k,
            "source_session_id": session_id,
            "selected_images": meta.selected_images,
        },
    )


@app.get("/sessions/{session_id}/debug")
def debug_session(session_id: str) -> dict:
    info = _mgr().debug_slots(session_id)
    if info is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    return {"session_id": session_id, "max_workers": 2, **info}
