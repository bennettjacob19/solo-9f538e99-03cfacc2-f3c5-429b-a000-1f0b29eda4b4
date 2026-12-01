"""Loss reporting and add-on (加练) session tests.

Covers the acceptance points:
  * confirmed-only, generation-order loss reports with finite/non-negative
    values and exact image counts; whole-batch atomic replacement;
  * K selection by loss descending, filename ascending on ties;
  * rejection when fewer than K images have reported losses;
  * the source session stays usable (fetch/confirm/correct losses) while a
    selection runs, and a selection observes one complete snapshot;
  * every creation is a new session starting at its first batch, reusing the
    source seed and batch size through the existing fetch/confirm endpoints;
  * the fixed roster and confirmation cursor survive a restart.
"""

import importlib
import threading
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import shutil

    samples = tmp_path / "samples"
    shutil.copytree(Path(__file__).resolve().parent.parent / "samples", samples)
    db = tmp_path / "progress.db"
    monkeypatch.setenv("IMAGE_DIR", str(samples))
    monkeypatch.setenv("DB_PATH", str(db))
    return samples, db


@pytest.fixture()
def client(env):
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def _create(client, seed=42, batch_size=3):
    r = client.post("/sessions", json={"seed": seed, "batch_size": batch_size})
    assert r.status_code == 201, r.text
    return r.json()


def _fetch(client, sid):
    r = client.get(f"/sessions/{sid}/batches/next")
    assert r.status_code == 200, r.text
    return r.json()


def _confirm(client, sid, idx):
    return client.post(f"/sessions/{sid}/confirm", json={"batch_idx": idx})


def _report(client, sid, idx, losses, *, raw=False):
    body = {"batch_idx": idx, "losses": losses}
    if raw:
        # httpx refuses NaN/Infinity in json=, so encode with allow_nan=True.
        import json

        return client.post(
            f"/sessions/{sid}/losses",
            content=json.dumps(body, allow_nan=True),
            headers={"content-type": "application/json"},
        )
    return client.post(f"/sessions/{sid}/losses", json=body)


def _report_and_confirm_batch(client, sid, idx):
    batch = _fetch(client, sid)
    assert batch["batch_idx"] == idx
    assert _confirm(client, sid, idx).status_code == 200
    return batch


def test_losses_only_for_confirmed_batches(client):
    sid = _create(client)["session_id"]
    batch = _fetch(client, sid)

    r = _report(client, sid, 0, [0.1] * len(batch["items"]))
    assert r.status_code == 409 and r.json()["code"] == "batch_not_confirmed"

    assert _confirm(client, sid, 0).status_code == 200
    r = _report(client, sid, 0, [0.1] * len(batch["items"]))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["images"] == [i["filename"] for i in batch["items"]]
    assert body["image_count"] == len(batch["items"])

    # Not-yet-existing batch index.
    r = _report(client, sid, 99, [0.1, 0.1])
    assert r.status_code == 404 and r.json()["code"] == "batch_not_found"


def test_loss_values_must_be_finite_non_negative_and_counted(client):
    sid = _create(client)["session_id"]
    _report_and_confirm_batch(client, sid, 0)

    # Wrong number of values: nothing stored.
    bad_count = _report(client, sid, 0, [0.3, 0.2])
    assert bad_count.status_code == 422
    assert bad_count.json()["code"] == "loss_count_mismatch"
    assert client.get(f"/sessions/{sid}/losses/0").status_code == 404

    for bad in ([-1.0, 0.5, 0.5], [True, 1, 2], ["1", 2, 3], [10**400, 1, 2]):
        r = _report(client, sid, 0, bad, raw=isinstance(bad[0], float))
        assert r.status_code == 422, (bad, r.text)
        assert r.json()["code"] == "invalid_loss"
    for bad in ([float("nan"), 1, 2], [float("inf"), 1, 2]):
        r = _report(client, sid, 0, bad, raw=True)
        assert r.status_code == 422, (bad, r.text)
        assert r.json()["code"] == "invalid_loss"

    ok = _report(client, sid, 0, [0, 0.25, 0.5])
    assert ok.status_code == 200 and ok.json()["losses"] == [0.0, 0.25, 0.5]


def test_whole_batch_report_replaces_previous_losses(client):
    sid = _create(client)["session_id"]
    _report_and_confirm_batch(client, sid, 0)
    assert _report(client, sid, 0, [9.0, 8.0, 7.0]).status_code == 200

    # A failed (partial-looking) correction must leave the old values intact.
    r = _report(client, sid, 0, [1.0, 2.0])
    assert r.status_code == 422
    assert client.get(f"/sessions/{sid}/losses/0").json()["losses"] == [9.0, 8.0, 7.0]

    # A valid correction replaces every value of the batch at once.
    r = _report(client, sid, 0, [4.0, 5.0, 6.0])
    assert r.status_code == 200 and r.json()["replaced_existing_report"] is True
    assert client.get(f"/sessions/{sid}/losses/0").json()["losses"] == [4.0, 5.0, 6.0]


def test_addon_rejects_when_fewer_losses_than_k(client):
    sid = _create(client)["session_id"]
    _report_and_confirm_batch(client, sid, 0)  # 3 images reported
    assert _report(client, sid, 0, [1.0, 2.0, 3.0]).status_code == 200

    r = client.post(f"/sessions/{sid}/addon", json={"k": 4})
    assert r.status_code == 422
    assert r.json()["code"] == "insufficient_losses"

    r = client.post(f"/sessions/{sid}/addon", json={"k": 0})
    assert r.status_code == 422  # rejected by schema (gt=0)

    r = client.post("/sessions/nope/addon", json={"k": 1})
    assert r.status_code == 404


def test_selection_orders_by_loss_desc_then_filename(client):
    sess = _create(client)["session_id"]

    # Distinct values in batch 0: 3.0 > 2.0 > 1.0 (delivery order).
    b0 = _fetch(client, sess)
    names0 = [i["filename"] for i in b0["items"]]
    assert _confirm(client, sess, 0).status_code == 200
    assert _report(client, sess, 0, [3.0, 2.0, 1.0]).status_code == 200
    # Batch 1: all tied at 0.5 (below batch 0's lowest 1.0).
    b1 = _fetch(client, sess)
    names1 = [i["filename"] for i in b1["items"]]
    assert _confirm(client, sess, 1).status_code == 200
    assert _report(client, sess, 1, [0.5] * len(names1)).status_code == 200

    # K=3: exact top-3 by value (selected list itself is sorted by loss desc,
    # so its set is the three batch-0 names).
    r = client.post(f"/sessions/{sess}/addon", json={"k": 3})
    assert r.status_code == 201, r.text
    assert set(r.json()["selected_images"]) == set(names0)
    # K=4: also the alphabetically first name of the tied batch 1.
    r = client.post(f"/sessions/{sess}/addon", json={"k": 4})
    assert r.status_code == 201, r.text
    selected = r.json()["selected_images"]
    assert set(selected) == set(names0) | {min(names1)}
    assert selected[:3] == names0  # highest losses first, in delivery order
    assert selected[3] == min(names1)


def test_tie_break_is_pure_filename_ascending(client):
    sess = _create(client)["session_id"]
    batch_names = []
    for idx in range(3):
        b = _report_and_confirm_batch(client, sess, idx)
        batch_names += [i["filename"] for i in b["items"]]
        assert _report(client, sess, idx, [1.0] * len(b["items"])).status_code == 200
    r = client.post(f"/sessions/{sess}/addon", json={"k": 3})
    assert r.status_code == 201
    assert r.json()["selected_images"] == sorted(batch_names)[:3]


def test_addon_is_new_session_reusing_seed_and_batch_size(client):
    sess = _create(client, seed=42, batch_size=3)
    source = sess["session_id"]
    for idx in range(2):
        b = _report_and_confirm_batch(client, source, idx)
        assert _report(client, source, idx, [3.0] * len(b["items"])).status_code == 200

    r1 = client.post(f"/sessions/{source}/addon", json={"k": 4})
    r2 = client.post(f"/sessions/{source}/addon", json={"k": 4})
    assert r1.status_code == r2.status_code == 201
    a1, a2 = r1.json(), r2.json()
    assert a1["session_id"] != a2["session_id"], "each creation is a new session"
    for a in (a1, a2):
        assert a["kind"] == "addon"
        assert a["seed"] == 42 and a["batch_size"] == 3
        assert a["next_batch"] == 0
        assert a["total_batches"] == 2  # ceil(4 / 3)
        assert a["selected_images"] == a1["selected_images"]

    # Existing endpoints fetch/confirm the add-on session from batch 0. The
    # roster is ordered by loss/filename, then shuffled by the original seed.
    b = _fetch(client, a1["session_id"])
    assert b["batch_idx"] == 0
    assert len(b["items"]) == 3
    first_names = {i["filename"] for i in b["items"]}
    assert _confirm(client, a1["session_id"], 0).status_code == 200
    nxt = _fetch(client, a1["session_id"])
    assert nxt["batch_idx"] == 1 and len(nxt["items"]) == 1
    # Roster is the exact set of selected images; no extras, no drops.
    assert first_names | {nxt["items"][0]["filename"]} == set(a1["selected_images"])
    assert first_names <= set(a1["selected_images"])

    # Add-on sessions do not accept further loss reports, nor source add-ons.
    assert _report(client, a1["session_id"], 0, [1.0, 1.0, 1.0]).status_code == 403
    assert client.post(
        f"/sessions/{a1['session_id']}/addon", json={"k": 1}
    ).status_code == 403


def test_source_stays_usable_during_selection(client, monkeypatch):
    """Fetch/confirm/loss-correct on the source must not wait on a pick, and
    the pick must reflect the single snapshot taken before those changes."""
    import app.main as main

    sess = _create(client, seed=7, batch_size=2)
    source = sess["session_id"]

    b0 = _fetch(client, source)
    names0 = [i["filename"] for i in b0["items"]]
    assert _confirm(client, source, 0).status_code == 200
    assert _report(client, source, 0, [5.0, 4.0]).status_code == 200

    b1 = _fetch(client, source)
    assert _confirm(client, source, 1).status_code == 200
    assert _report(client, source, 1, [0.1, 0.1]).status_code == 200

    store = main.manager._store
    original = store.confirmed_batch_losses
    in_snapshot = threading.Event()
    release = threading.Event()

    def slow_snapshot(session_id):
        # Read first: this fixes the instant the selection observes.
        snapshot = original(session_id)
        in_snapshot.set()
        release.wait(timeout=5)
        return snapshot

    monkeypatch.setattr(store, "confirmed_batch_losses", slow_snapshot)
    result: dict = {}

    def do_create():
        result["response"] = client.post(f"/sessions/{source}/addon", json={"k": 2})

    t = threading.Thread(target=do_create)
    t.start()
    assert in_snapshot.wait(timeout=5), "selection did not reach the snapshot"

    # While the snapshot is paused, the source session still works: fetch,
    # confirm and report the next batch, and correct an earlier report.
    b2 = _fetch(client, source)
    assert b2["batch_idx"] == 2
    assert _confirm(client, source, 2).status_code == 200
    assert _report(client, source, 2, [9.0, 9.0]).status_code == 200
    assert _report(client, source, 1, [8.0, 8.0]).status_code == 200

    release.set()
    t.join(timeout=10)
    assert result["response"].status_code == 201
    # The selection reflects the snapshot: batch 0's 5.0/4.0 win over the
    # later 9.0/8.0 corrections made while the pick was paused.
    assert result["response"].json()["selected_images"] == names0

    # The corrections themselves are stored on the source as usual.
    assert client.get(f"/sessions/{source}/losses/1").json()["losses"] == [8.0, 8.0]


def test_restart_keeps_roster_and_progress(env, client):
    samples, db = env
    sess = _create(client, seed=9, batch_size=2)
    source = sess["session_id"]
    for idx in range(3):
        _report_and_confirm_batch(client, source, idx)
        assert _report(client, source, idx, [float(idx + 1)] * 2).status_code == 200

    addon = client.post(f"/sessions/{source}/addon", json={"k": 5}).json()
    aid = addon["session_id"]
    roster = addon["selected_images"]
    b0 = _fetch(client, aid)
    sig_before = [
        (i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
        for i in b0["items"]
    ]
    assert _confirm(client, aid, 0).status_code == 200
    b1 = _fetch(client, aid)
    assert b1["batch_idx"] == 1
    sha_b1 = b1["batch_sha256"]
    sig_b1 = [
        (i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
        for i in b1["items"]
    ]

    client.__exit__(None, None, None)
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client2:
        detail = client2.get(f"/sessions/{aid}").json()
        assert detail["kind"] == "addon"
        assert detail["selected_images"] == roster
        assert detail["next_batch"] == 1
        again0 = _fetch(client2, aid)
        assert again0["batch_idx"] == 1
        assert again0["batch_sha256"] == sha_b1
        assert [
            (i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
            for i in again0["items"]
        ] == sig_b1
        # Source session is still there too.
        assert client2.get(f"/sessions/{source}").json()["next_batch"] == 3


def test_addon_cannot_report_and_docs_cover_endpoints(client):
    schema = client.get("/openapi.json").json()
    assert "/sessions/{session_id}/losses" in schema["paths"]
    assert "/sessions/{session_id}/addon" in schema["paths"]
    assert client.get("/docs").status_code == 200
