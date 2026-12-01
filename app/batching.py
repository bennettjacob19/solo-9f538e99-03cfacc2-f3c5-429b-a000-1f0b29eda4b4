"""Deterministic batch engine.

Given a fixed image directory, seed and batch size, every batch is fully
deterministic:

* the shuffle order is derived only from (seed, sorted file list);
* the crop box of every image is derived from (seed, batch_idx, index);
* Pillow is used with fixed decode/save parameters, so the produced PNG
  bytes are byte-identical across processes and restarts.

Nothing in this module touches the database or the network.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

# Fixed output geometry so the training side gets uniform tensors.
CROP_SIZE = 224
# Pillow save parameters are pinned so output bytes do not depend on the
# Pillow version's default settings.
PNG_SAVE_KWARGS: dict[str, object] = {"compress_level": 6, "optimize": False}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


class BadImageError(Exception):
    """One or more images in the batch could not be decoded.

    ``filenames`` lists every offending file (basename only) so the caller
    can report them to the training side without advancing the cursor.
    """

    def __init__(self, filenames: list[str]):
        self.filenames = filenames
        super().__init__(f"bad images: {', '.join(filenames)}")


@dataclass(frozen=True)
class BatchItem:
    filename: str
    width: int
    height: int
    left: int
    top: int
    sha256: str
    png_bytes: bytes


@dataclass(frozen=True)
class BatchResult:
    batch_idx: int
    items: list[BatchItem]
    sha256: str


def list_image_files(image_dir: Path) -> list[Path]:
    """Return image files sorted by name; sorting removes FS readdir jitter."""
    return sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def manifest_hex(image_dir: Path) -> str:
    """Stable fingerprint of the sample set (names + sizes, sorted)."""
    entries = [f"{p.name}:{p.stat().st_size}" for p in list_image_files(image_dir)]
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def roster_files(image_dir: Path, names: list[str]) -> list[Path]:
    """Resolve a fixed image roster (add-on session) to sorted paths.

    Names not present on disk resolve to a non-existent path; building such
    a batch then reports the filename through BadImageError, exactly like a
    corrupt original image, instead of silently changing the roster.
    """
    paths = [image_dir / name for name in names]
    return sorted(paths, key=lambda p: p.name)


def roster_manifest(image_dir: Path, names: list[str]) -> str:
    """Fingerprint of a fixed roster (names + sizes), sorted by name."""
    entries = [
        f"{p.name}:{p.stat().st_size if p.is_file() else -1}"
        for p in roster_files(image_dir, names)
    ]
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def shuffled_order(num_images: int, seed: int) -> list[int]:
    """Deterministic permutation of ``range(num_images)`` for the seed."""
    rng = random.Random(seed)
    order = list(range(num_images))
    rng.shuffle(order)
    return order


def plan_batches(num_images: int, batch_size: int) -> list[tuple[int, int]]:
    """Split image indices into (start, end) ranges; the last batch may be short."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [
        (start, min(start + batch_size, num_images))
        for start in range(0, num_images, batch_size)
    ]


def _crop_rng(seed: int, batch_idx: int, index: int) -> random.Random:
    # Independent stream per image slot so adding/removing other batches
    # never perturbs an existing crop.
    return random.Random(f"crop:{seed}:{batch_idx}:{index}")


def _load_and_crop(path: Path, left: int, top: int) -> bytes:
    """Decode the image, crop, and re-encode to deterministic PNG bytes."""
    with Image.open(path) as im:
        im.load()  # force decode now so corrupt files raise here
        im = im.convert("RGB")
        cropped = im.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
        from io import BytesIO

        buf = BytesIO()
        cropped.save(buf, format="PNG", **PNG_SAVE_KWARGS)
        return buf.getvalue()


def build_batch(
    image_dir: Path,
    *,
    seed: int,
    batch_size: int,
    batch_idx: int,
    build_delay: float = 0.0,
    roster: list[str] | None = None,
) -> BatchResult:
    """Build one batch deterministically.

    ``roster`` fixes the image list (names in the image directory) for an
    add-on session. When it is ``None`` the directory listing is used. In
    both cases the list is sorted by filename and shuffled with the seed,
    so the same roster always yields the same batches. The roster keeps its
    length even if a file is deleted afterwards (the name still resolves
    to a path), so later batches are never reshaped; the missing file
    surfaces as BadImageError instead.

    Raises :class:`BadImageError` (with all bad filenames in the batch)
    instead of returning partial data. The caller is expected to retry the
    same batch after the files are repaired.
    """
    files = (
        list_image_files(image_dir)
        if roster is None
        else roster_files(image_dir, roster)
    )
    if not files:
        raise BadImageError([])
    order = shuffled_order(len(files), seed)
    spans = plan_batches(len(files), batch_size)
    if not 0 <= batch_idx < len(spans):
        raise IndexError(f"batch_idx {batch_idx} out of range (0..{len(spans) - 1})")

    start, end = spans[batch_idx]
    slots = order[start:end]

    bad: list[str] = []
    items: list[BatchItem] = []
    for index, file_idx in enumerate(slots):
        path = files[file_idx]
        rng = _crop_rng(seed, batch_idx, index)
        try:
            with Image.open(path) as probe:
                probe.load()
                width, height = probe.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            bad.append(path.name)
            continue
        if width < CROP_SIZE or height < CROP_SIZE:
            bad.append(path.name)
            continue
        left = rng.randrange(0, width - CROP_SIZE + 1)
        top = rng.randrange(0, height - CROP_SIZE + 1)
        try:
            png = _load_and_crop(path, left, top)
        except (UnidentifiedImageError, OSError, ValueError):
            bad.append(path.name)
            continue
        items.append(
            BatchItem(
                filename=path.name,
                width=width,
                height=height,
                left=left,
                top=top,
                sha256=hashlib.sha256(png).hexdigest(),
                png_bytes=png,
            )
        )

    if bad:
        raise BadImageError(sorted(set(bad)))

    if build_delay:
        # Test hook: simulate slow augmentation so prefetch ordering can be
        # exercised deterministically. Never enabled in normal operation.
        import time

        time.sleep(build_delay)

    digest = hashlib.sha256(
        b"|".join(item.sha256.encode("ascii") for item in items)
    ).hexdigest()
    return BatchResult(batch_idx=batch_idx, items=items, sha256=digest)


def batch_filenames(
    image_dir: Path,
    *,
    seed: int,
    batch_size: int,
    batch_idx: int,
    roster: list[str] | None = None,
) -> list[str]:
    """Filenames of one batch, in delivery (generation) order.

    Pure function of the session parameters: used to attach generation-order
    filenames to loss reports without reading any in-memory prefetch state.
    """
    files = (
        list_image_files(image_dir)
        if roster is None
        else roster_files(image_dir, roster)
    )
    order = shuffled_order(len(files), seed)
    spans = plan_batches(len(files), batch_size)
    if not 0 <= batch_idx < len(spans):
        raise IndexError(f"batch_idx {batch_idx} out of range (0..{len(spans) - 1})")
    start, end = spans[batch_idx]
    return [files[file_idx].name for file_idx in order[start:end]]


def total_batches(
    image_dir: Path, batch_size: int, roster: list[str] | None = None
) -> int:
    count = (
        len(list_image_files(image_dir))
        if roster is None
        else len(roster)
    )
    return len(plan_batches(count, batch_size))
