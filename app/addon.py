"""Add-on (加练) selection and loss-report validation.

The training side reports losses for whole confirmed batches of an original
session. When it asks for an add-on session, the caller supplies ``K``: the
manager then picks the ``K`` original images with the highest reported loss,
breaking ties by filename ascending, and rejects the request if fewer than
``K`` losses have been reported.

Snapshot rule: a selection observes exactly one consistent instant of the
source session's reported losses. The store returns an already-filtered,
already-ordered snapshot (confirmed batches only, whole-batch rows only),
and the selection is computed from that list alone -- no second read, no
incremental merge. Every successful creation is a new session (with a
random id suffix) that starts at its first batch, even if an earlier
add-on used the same roster.

The add-on session's roster is the selected filename list, persisted with
the session. It is what the deterministic engine shuffles with the original
seed, so after a restart the same roster and confirmation cursor rebuild
the same batches.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets


class RequestError(Exception):
    """A request cannot be served; carries an HTTP status and stable code."""

    def __init__(self, status: int, code: str, detail: str):
        self.status = status
        self.code = code
        self.detail = detail
        super().__init__(detail)


def validate_losses(losses: list[float]) -> list[float]:
    """Return losses as floats, or raise RequestError(422).

    Every value must be a real number (not bool), finite and non-negative.
    Validation is all-or-nothing: the caller only writes after this passes,
    so a batch's stored losses are never partially replaced.
    """
    normalized: list[float] = []
    for i, value in enumerate(losses):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RequestError(
                422, "invalid_loss", f"losses[{i}] must be a number"
            )
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise RequestError(
                422, "invalid_loss", f"losses[{i}] is out of range"
            ) from None
        if not math.isfinite(number):
            raise RequestError(
                422, "invalid_loss", f"losses[{i}] must be finite (got {value!r})"
            )
        if number < 0:
            raise RequestError(
                422, "invalid_loss", f"losses[{i}] must be non-negative (got {number})"
            )
        normalized.append(number)
    return normalized


def select_images(
    snapshot: list[tuple[int, list[float], list[str]]], k: int
) -> list[str]:
    """Pick the K highest-loss images; ties by filename ascending.

    ``snapshot`` is the list returned by ``Store.confirmed_batch_losses``.
    Raises RequestError(422, "insufficient_losses") when fewer than K images
    have a reported loss.
    """
    candidates: list[tuple[float, str]] = []
    for _batch_idx, losses, images in snapshot:
        if len(losses) != len(images):
            # Cannot happen through the API (reports validate both together);
            # refuse rather than guess which loss belongs to which image.
            raise RequestError(
                500, "corrupt_losses", "stored losses do not match image count"
            )
        for loss, image in zip(losses, images):
            candidates.append((loss, image))

    if len(candidates) < k:
        raise RequestError(
            422,
            "insufficient_losses",
            f"{len(candidates)} image(s) have reported losses; K={k} requested",
        )

    # Highest loss first; equal losses sort by filename ascending.
    candidates.sort(key=lambda c: (-c[0], c[1]))
    return [image for _loss, image in candidates[:k]]


def make_addon_session_id(source_session_id: str, images: list[str]) -> str:
    """Id for a newly created add-on session.

    Each successful creation is a *new* session starting from its first
    batch (even if an earlier add-on session used the same roster), so the
    id carries a random suffix on top of a readable roster digest.
    """
    raw = json.dumps(
        {"source": source_session_id, "images": images},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:8]
    return f"addon-{digest}-{secrets.token_hex(4)}"
