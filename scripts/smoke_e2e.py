#!/usr/bin/env python3
"""End-to-end smoke test against a real uvicorn process.

Scenarios exercised (the acceptance points from the spec):

  1. Session creation and deterministic batch fetch (shuffle + random crop).
  2. Prefetch ordering: with slow builds, batch 1 can finish first, but the
     next-batch endpoint must still deliver batch 0 until it is confirmed.
  3. Repeated / gap confirmations never skip a batch.
  4. Restart before confirming the current batch: resume at the same batch
     index with byte-identical images and crop boxes.
  5. Corrupt image: HTTP 422 with the offending filename, no cursor advance,
     and the same batch succeeds after the file is repaired.
  6. /docs is served.
  7. Loss reports: confirmed batches only, generation-order values, exact
     count, whole-batch replacement, rejection of bad values.
  8. Add-on sessions: K highest losses (ties by filename), rejection below
     K reported losses, source session usable while picking, creation before
     and after correcting losses, restart resumes the pinned roster.

The script provisions its own temp directories and starts/stops uvicorn
itself, so it can also run against the container image by pointing
BASE_URL at the container and skipping the --spawn behavior (see README).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def wait_port(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"server on port {port} did not come up")


def spawn_server(venv_python: str, image_dir: Path, db_path: Path,
                 port: int, build_delay: float) -> subprocess.Popen:
    env = os.environ.copy()
    env["IMAGE_DIR"] = str(image_dir)
    env["DB_PATH"] = str(db_path)
    env["BUILD_DELAY"] = str(build_delay)
    cmd = [
        venv_python, "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    wait_port(port)
    return proc


def stop(proc: subprocess.Popen) -> str:
    proc.send_signal(signal.SIGINT)
    try:
        out, _ = proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    return out


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    parser.add_argument("--port", type=int, default=8077)
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="batch-smoke-"))
    image_dir = work / "samples"
    db_path = work / "progress.db"
    shutil.copytree(ROOT / "samples", image_dir)
    print(f"workdir: {work}")

    # ---------------------------------------------------------------- server 1
    print("[1] start server with BUILD_DELAY=0.3 (slow augmentation)")
    proc = spawn_server(args.python, image_dir, db_path, args.port, build_delay=0.3)
    base = f"http://127.0.0.1:{args.port}"
    try:
        check(httpx.get(f"{base}/docs").status_code == 200, "/docs is served")
        check(httpx.get(f"{base}/health").status_code == 200, "/health ok")

        print("[2] create session seed=42 batch_size=3 (10 imgs -> 4 batches)")
        r = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3})
        check(r.status_code == 201, f"session created: {r.status_code}")
        sess = r.json()
        sid = sess["session_id"]
        check(sess["total_batches"] == 4, "total_batches == 4")

        # Idempotent creation.
        r2 = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3}).json()
        check(r2["session_id"] == sid and r2["created"] is False,
              "same seed/size resolves to same session (idempotent)")

        print("[3] prefetch ordering: two workers, later batch may finish first")
        # Give the two workers time to be deep into batch 0 and batch 1.
        time.sleep(0.4)
        debug = httpx.get(f"{base}/sessions/{sid}/debug").json()
        idxs = sorted(s["batch_idx"] for s in debug["slots"])
        check(idxs == [0, 1], f"exactly current+one prefetch slot: {idxs}")

        t0 = time.time()
        b0 = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        dt = time.time() - t0
        check(b0["batch_idx"] == 0, "first delivery is batch 0 even if 1 finished first")
        check(dt < 0.55, f"GET returned quickly thanks to prefetch ({dt:.2f}s)")

        # Without confirming, re-fetch keeps returning batch 0.
        b0_again = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        check(b0_again["batch_sha256"] == b0["batch_sha256"],
              "re-fetch before confirm returns identical bytes")

        print("[4] confirmation rules: gap refused, duplicate does not skip")
        gap = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": 2})
        check(gap.status_code == 409 and gap.json()["status"] == "gap",
              "confirming a future batch is rejected (no skip)")
        ok = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": 0})
        check(ok.status_code == 200 and ok.json()["next_batch"] == 1,
              "confirm batch 0 -> cursor 1")
        dup = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": 0})
        check(dup.status_code == 409 and dup.json()["status"] == "duplicate"
              and dup.json()["next_batch"] == 1,
              "duplicate confirmation leaves cursor at 1")

        print("[5] fetch batch 1 but DO NOT confirm, then restart")
        b1 = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        check(b1["batch_idx"] == 1, "current unconfirmed batch is 1")
        items_sig = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
                     for i in b1["items"]]
        raw_sig = [
            hashlib.sha256(base64.b64decode(i["png_base64"])).hexdigest()
            for i in b1["items"]
        ]
    finally:
        log1 = stop(proc)

    # ---------------------------------------------------------------- server 2
    print("[6] restart server against the same SQLite file and images")
    proc = spawn_server(args.python, image_dir, db_path, args.port, build_delay=0.0)
    try:
        r = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3}).json()
        check(r["session_id"] == sid and r["next_batch"] == 1,
              "restart resumes at first unconfirmed batch (1)")
        b1b = httpx.get(f"{base}/sessions/{sid}/batches/next").json()
        check(b1b["batch_idx"] == 1, "restarted service still delivers batch 1")
        check(b1b["batch_sha256"] == b1["batch_sha256"],
              "batch-level sha256 identical after restart")
        items_sig2 = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
                      for i in b1b["items"]]
        check(items_sig2 == items_sig,
              "filenames, crop boxes and per-image hashes identical after restart")
        raw_sig2 = [
            hashlib.sha256(base64.b64decode(i["png_base64"])).hexdigest()
            for i in b1b["items"]
        ]
        check(raw_sig2 == raw_sig, "decoded image bytes identical after restart")

        print("[7] corrupt image: 422 names the file, no advance, retry works")
        # Finish the original session first; its manifest predates the
        # corruption, so the bad-image scenario gets its own session whose
        # manifest includes the corrupt file.
        cursor = httpx.get(f"{base}/sessions/{sid}").json()["next_batch"]
        for idx in range(cursor, 4):
            rr = httpx.get(f"{base}/sessions/{sid}/batches/next")
            check(rr.status_code == 200 and rr.json()["batch_idx"] == idx,
                  f"draining original session batch {idx}")
            cr = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": idx})
            check(cr.status_code == 200, f"confirm batch {idx}")
        check(httpx.get(f"{base}/sessions/{sid}/batches/next").status_code == 409,
              "original session fully confirmed (409 end-of-stream)")

        bad = image_dir / "broken.jpg"
        bad.write_bytes(b"\xff\xd8\xff\xe0" + b"not-an-image" * 30)
        bad_sess = httpx.post(
            f"{base}/sessions", json={"seed": 5, "batch_size": 2}
        ).json()
        bsid = bad_sess["session_id"]
        check(bsid != sid, "corrupt-file run gets its own session")
        bad_cursor = 0
        while True:
            rr = httpx.get(f"{base}/sessions/{bsid}/batches/next")
            if rr.status_code == 422:
                break
            idx = rr.json()["batch_idx"]
            cr = httpx.post(f"{base}/sessions/{bsid}/confirm",
                            json={"batch_idx": idx})
            check(cr.status_code == 200, f"confirm batch {idx} while hunting bad file")
            bad_cursor = idx + 1
        err = rr.json()
        check(err["bad_images"] == ["broken.jpg"],
              f"422 reports the bad filename: {err.get('bad_images')}")
        check(httpx.get(f"{base}/sessions/{bsid}").json()["next_batch"] == bad_cursor,
              "cursor held at the failing batch")
        rr2 = httpx.get(f"{base}/sessions/{bsid}/batches/next")
        check(rr2.status_code == 422, "retry still 422 while file stays broken")
        check(httpx.get(f"{base}/sessions/{bsid}").json()["next_batch"] == bad_cursor,
              "cursor did not advance on bad batch")

        from PIL import Image

        Image.new("RGB", (256, 256), (9, 9, 9)).save(bad, format="PNG")
        rr3 = httpx.get(f"{base}/sessions/{bsid}/batches/next")
        check(rr3.status_code == 200 and rr3.json()["batch_idx"] == bad_cursor,
              "same batch succeeds after repair (retry, no skip)")

        print("[8] drain remaining batches of the bad-file session; end -> 409")
        idx = bad_cursor + 1
        total_b = bad_sess["total_batches"]
        httpx.post(f"{base}/sessions/{bsid}/confirm",
                   json={"batch_idx": bad_cursor})
        while idx < total_b:
            rr = httpx.get(f"{base}/sessions/{bsid}/batches/next")
            check(rr.status_code == 200 and rr.json()["batch_idx"] == idx,
                  f"draining batch {idx} in order")
            httpx.post(f"{base}/sessions/{bsid}/confirm", json={"batch_idx": idx})
            idx += 1
        check(httpx.get(f"{base}/sessions/{bsid}/batches/next").status_code == 409,
              f"all {total_b} batches confirmed -> 409")
    finally:
        log2 = stop(proc)

    # ------------------------------------------- losses + add-on (fresh DB)
    print("[9] loss reports and add-on selection (dedicated DB, pristine images)")
    addon_db = work / "addon.db"
    proc = spawn_server(args.python, image_dir, addon_db, args.port, build_delay=0.0)
    try:
        src = httpx.post(f"{base}/sessions", json={"seed": 33, "batch_size": 3}).json()
        src_id = src["session_id"]

        b0 = httpx.get(f"{base}/sessions/{src_id}/batches/next").json()
        names0 = [i["filename"] for i in b0["items"]]
        check(b0["batch_idx"] == 0 and len(names0) == 3, "source batch 0 fetched")
        bad = httpx.post(f"{base}/sessions/{src_id}/losses",
                         json={"batch_idx": 0, "losses": [0.5, 0.4, 0.3]})
        check(bad.status_code == 409 and bad.json()["code"] == "batch_not_confirmed",
              "loss report for an unconfirmed batch is refused")
        check(httpx.post(f"{base}/sessions/{src_id}/confirm",
                         json={"batch_idx": 0}).status_code == 200, "confirm source batch 0")
        ok = httpx.post(f"{base}/sessions/{src_id}/losses",
                        json={"batch_idx": 0, "losses": [0.5, 0.4, 0.3]})
        check(ok.status_code == 200 and ok.json()["images"] == names0,
              "report stored against generation-order filenames")

        b1 = httpx.get(f"{base}/sessions/{src_id}/batches/next").json()
        names1 = [i["filename"] for i in b1["items"]]
        check(b1["batch_idx"] == 1, "source batch 1 fetched")
        check(httpx.post(f"{base}/sessions/{src_id}/confirm",
                         json={"batch_idx": 1}).status_code == 200, "confirm source batch 1")
        check(httpx.post(f"{base}/sessions/{src_id}/losses",
                         json={"batch_idx": 1, "losses": [2.0, 1.0, 0.0]}).status_code == 200,
              "second batch losses reported")

        r = httpx.post(f"{base}/sessions/{src_id}/losses",
                       json={"batch_idx": 0, "losses": [0.5, 0.4]})
        check(r.status_code == 422 and r.json()["code"] == "loss_count_mismatch",
              "wrong loss count is refused")
        check(httpx.get(f"{base}/sessions/{src_id}/losses/0").json()["losses"]
              == [0.5, 0.4, 0.3], "failed report left old losses untouched")
        r = httpx.post(f"{base}/sessions/{src_id}/losses",
                       json={"batch_idx": 0, "losses": [1, -2, 3]})
        check(r.status_code == 422 and r.json()["code"] == "invalid_loss",
              "negative loss is refused")

        r = httpx.post(f"{base}/sessions/{src_id}/addon", json={"k": 7})
        check(r.status_code == 422 and r.json()["code"] == "insufficient_losses",
              "K larger than the reported image count is refused")

        # Creation BEFORE correcting losses: top values are 2.0/1.0 (batch 1).
        pre = httpx.post(f"{base}/sessions/{src_id}/addon", json={"k": 4}).json()
        selected_pre = pre["selected_images"]
        check(pre["kind"] == "addon" and pre["next_batch"] == 0,
              "add-on starts at its first batch")
        check(pre["seed"] == 33 and pre["batch_size"] == 3,
              "add-on reuses the source seed and batch size")
        check(selected_pre[:2] == [names1[0], names1[1]],
              f"highest losses picked first: {selected_pre}")
        check(set(selected_pre[2:]) == set(names0[:2]), "remaining slots are 0.5/0.4")

        # While a source batch stays fetchable, correct losses for both batches.
        b2 = httpx.get(f"{base}/sessions/{src_id}/batches/next").json()
        check(b2["batch_idx"] == 2, "source still delivers batch 2 during add-on work")
        check(httpx.post(f"{base}/sessions/{src_id}/losses",
                         json={"batch_idx": 0, "losses": [9.0, 8.0, 7.0]}).json()
              ["replaced_existing_report"] is True, "batch 0 losses corrected")
        check(httpx.post(f"{base}/sessions/{src_id}/losses",
                         json={"batch_idx": 1, "losses": [0.1, 0.1, 0.1]}).status_code == 200,
              "batch 1 losses corrected")

        # Creation AFTER correction: batch 0's 9/8/7 win; same K, new session.
        post = httpx.post(f"{base}/sessions/{src_id}/addon", json={"k": 4}).json()
        check(post["session_id"] != pre["session_id"],
              "a later creation is a separate new session")
        check(post["selected_images"] == names0 + [sorted(names1)[0]],
              f"corrected losses drive the new selection: {post['selected_images']}")

        # The add-on session runs through the ordinary fetch/confirm endpoints.
        a0 = httpx.get(f"{base}/sessions/{post['session_id']}/batches/next").json()
        check(a0["batch_idx"] == 0 and len(a0["items"]) == 3,
              "add-on batch 0 has 3 of the 4 selected images")
        check(set(i["filename"] for i in a0["items"]) == set(post["selected_images"][:3]),
              "add-on batch 0 only contains selected images")
        check(httpx.post(f"{base}/sessions/{post['session_id']}/confirm",
                         json={"batch_idx": 0}).status_code == 200, "confirm add-on batch 0")
        a1 = httpx.get(f"{base}/sessions/{post['session_id']}/batches/next").json()
        check(a1["batch_idx"] == 1 and len(a1["items"]) == 1,
              "add-on batch 1 is the short last batch")
        addon_sha = a1["batch_sha256"]
        addon_items = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
                       for i in a1["items"]]
        addon_id = post["session_id"]
        addon_roster = post["selected_images"]
        check(httpx.post(f"{base}/sessions/{addon_id}/losses",
                         json={"batch_idx": 0, "losses": [1, 1, 1]}).status_code == 403,
              "add-on sessions do not accept loss reports")

        print("[10] restart: add-on keeps its pinned roster and confirmation progress")
    finally:
        log3 = stop(proc)

    proc = spawn_server(args.python, image_dir, addon_db, args.port, build_delay=0.0)
    try:
        detail = httpx.get(f"{base}/sessions/{addon_id}").json()
        check(detail["kind"] == "addon" and detail["selected_images"] == addon_roster,
              "restart restores the fixed add-on roster")
        check(detail["next_batch"] == 1, "restart resumes at the unconfirmed add-on batch")
        again = httpx.get(f"{base}/sessions/{addon_id}/batches/next").json()
        check(again["batch_idx"] == 1 and again["batch_sha256"] == addon_sha,
              "add-on batch bytes identical after restart")
        check([(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
               for i in again["items"]] == addon_items,
              "add-on batch names/crops/hashes identical after restart")
        check(httpx.post(f"{base}/sessions/{addon_id}/confirm",
                         json={"batch_idx": 1}).status_code == 200, "finish add-on session")
        check(httpx.get(f"{base}/sessions/{addon_id}/batches/next").status_code == 409,
              "add-on session fully confirmed -> 409")
        # Source losses still available after restart (for another add-on).
        check(httpx.get(f"{base}/sessions/{src_id}/losses/0").json()["losses"]
              == [9.0, 8.0, 7.0], "source loss reports survive restart")
    finally:
        log4 = stop(proc)

    print(f"\nALL SMOKE CHECKS PASSED (artifacts left in {work})")
    (work / "server1.log").write_text(log1)
    (work / "server2.log").write_text(log2)
    (work / "server3.log").write_text(log3)
    (work / "server4.log").write_text(log4)


if __name__ == "__main__":
    main()
