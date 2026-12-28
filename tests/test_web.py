from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

from fabric.config import Settings
from fabric.erp.schema import Correction, Inspection, Lot, MendingEntry
from fabric.web.app import create_app
from tests.cloth import plain, with_stain
from tests.conftest import DarkSpots

pytestmark = pytest.mark.db


@pytest.fixture
def client(test_settings: Settings, session: Session, lot: Lot) -> Iterator[TestClient]:
    with TestClient(create_app(test_settings, DarkSpots()), base_url="http://localhost") as made:
        yield made


def inspect(client: TestClient, lot: Lot, photo: bytes, **changes):
    data = {"lot_id": lot.id, "roll": 2, "metre": "14.5", **changes}
    return client.post("/inspect", data=data, files={"photo": ("a.jpg", photo, "image/jpeg")})


def test_from_a_photo_to_a_mended_lot(client, session, lot, photo_file):
    """The whole way: photograph a fault, approve the draft, see the lot, mend it."""
    page = inspect(client, lot, photo_file(with_stain(plain()))).text
    assert "Oil spot" in page and "90% sure" in page and "<polygon" in page
    entry = session.scalar(select(MendingEntry))

    client.post("/person", data={"number": 1})
    page = client.post(
        f"/entries/{entry.id}/approve", data={"kind": "Hole", "work": "cut out"}
    ).text
    assert "Approved by Imran" in page
    correction = session.scalar(select(Correction))
    assert (correction.old, correction.new, correction.made_by) == (
        "Oil Spot",
        "Hole",
        "Imran, inspection",
    )
    assert lot.number in client.get("/lots").text
    assert "Hole" in client.get("/entries?status=approved").text
    assert "Mended" in client.post(f"/entries/{entry.id}/mended").text
    assert "Every fault found so far is mended" in client.get("/lots").text


def test_the_list_of_waiting_drafts_stays_up_to_date(client, session, lot, photo_file):
    """After a photo or a decision the server says so, and the page fetches the list again."""
    answer = inspect(client, lot, photo_file(with_stain(plain())))
    entry = session.scalar(select(MendingEntry))
    page = client.get("/").text
    assert f'hx-trigger="{answer.headers["HX-Trigger"]} from:body"' in page
    assert f'href="/entries/{entry.id}"' in page

    answer = client.post(f"/entries/{entry.id}/no-fault")
    assert answer.headers["HX-Trigger"] == "drafts-changed"
    assert f'href="/entries/{entry.id}"' not in client.get("/").text


def test_the_saved_photo_is_shown_without_hidden_details(client, session, lot, photo_file):
    inspect(client, lot, photo_file(plain()))
    inspection = session.scalar(select(Inspection))
    answer = client.get(f"/photos/{inspection.id}")
    assert answer.headers["content-type"] == "image/jpeg" and b"Exif" not in answer.content
    assert client.get(f"/photos/{uuid.uuid4()}").status_code == 404


def test_a_missed_fault_can_be_shown(client, session, lot, photo_file):
    page = inspect(client, lot, photo_file(plain())).text
    assert "No fault found" in page
    address = re.search(r"/inspections/[-\w]+/missed", page).group()
    for nothing in ("", "0.1,0.1,0.1,0.2", "nan,0.1,0.3,0.2", "2,2,3,3"):  # the last: outside
        answer = client.post(address, data={"kind": "Slub", "box": nothing})
        assert answer.status_code == 422 and "Draw a box" in answer.text
    page = client.post(address, data={"kind": "Slub", "box": "0.1,0.1,0.3,0.2"}).text
    assert "Slub" in page and "Approved by" in page
    assert session.scalar(select(Correction)).what == "missed fault"
    # The menders see the box that was drawn: 0.1 of 320 pixels is 32, 0.1 of 240 is 24.
    entry = session.scalar(select(MendingEntry))
    for shown in (page, client.get(f"/entries/{entry.id}").text):
        assert 'points="32.0,24.0 96.0,24.0 96.0,48.0 32.0,48.0 "' in shown


def test_dark_and_broken_photos_are_refused_before_the_model_looks(
    client, session, lot, photo_file
):
    dark = inspect(client, lot, photo_file(plain() // 8))
    assert dark.status_code == 422 and "too dark" in dark.text
    assert dark.headers["HX-Retarget"] == "#problem"
    assert "can&#39;t be read" in inspect(client, lot, b"not a photo").text
    assert session.scalar(select(func.count(Inspection.id))) == 0


def test_nobody_reads_approved_when_saving_failed(test_settings, session, lot, photo_file):
    """The database refuses at the very last moment, when the changes are made permanent."""
    app = create_app(test_settings, DarkSpots())
    with TestClient(app, base_url="http://localhost", raise_server_exceptions=False) as client:
        inspect(client, lot, photo_file(with_stain(plain())))
        entry = session.scalar(select(MendingEntry))

        def refuse(_: Session) -> None:
            raise RuntimeError("the disk is full")

        event.listen(app.state.sessions, "before_commit", refuse)
        answer = client.post(f"/entries/{entry.id}/approve", data={"kind": "Hole", "work": "mend"})
        assert answer.status_code == 500 and "Approved" not in answer.text


def test_choosing_a_person_never_leads_to_another_website(client):
    from_there = {"referer": "http://localhost//evil.test/lots"}
    answer = client.post("/person", data={"number": 1}, headers=from_there, follow_redirects=False)
    assert answer.headers["location"] == "/evil.test/lots"


def test_a_huge_upload_is_refused(test_settings, session, lot):
    small = test_settings.model_copy(update={"max_upload_mb": 1})
    with TestClient(create_app(small, DarkSpots()), base_url="http://localhost") as client:
        assert "larger than 1 MB" in inspect(client, lot, b"x" * 1_100_000).text


def test_a_place_outside_the_lot_is_refused(client, lot, photo_file):
    answer = inspect(client, lot, photo_file(plain()), roll=99)
    assert answer.status_code == 422 and "rolls 1 to 6" in answer.text


def test_the_phone_can_send_twice_without_recording_twice(client, session, lot, photo_file):
    data = {"id": str(uuid.uuid4()), "lot_id": lot.id, "roll": 1, "metre": 3}
    data["taken_at"] = "2026-12-20T08:30:00Z"
    photo = photo_file(with_stain(plain()))
    answers = [
        client.post("/api/inspections", data=data, files={"photo": ("a.jpg", photo)})
        for _ in range(2)
    ]
    assert [a.status_code for a in answers] == [201, 200]
    assert answers[0].json() == answers[1].json()
    inspection = session.scalar(select(Inspection))
    assert inspection.source == "phone" and inspection.taken_at.day == 20
    assert "sent from the phone page" in client.get(f"/entries/{answers[0].json()['entry']}").text


def test_the_phone_gets_reasons_it_can_show(client, lot, photo_file):
    data = {"id": str(uuid.uuid4()), "lot_id": lot.id, "roll": 99, "metre": 3}
    answer = client.post("/api/inspections", data=data, files={"photo": photo_file(plain())})
    assert answer.status_code == 422 and "rolls 1 to 6" in answer.json()["detail"]


def test_other_sites_cannot_post_here(client):
    answer = client.post("/person", data={"number": 1}, headers={"Origin": "http://evil.test"})
    assert answer.status_code == 403


def test_pages_run_only_their_own_scripts(client):
    policy = client.get("/").headers["Content-Security-Policy"]
    assert "script-src 'self' 'wasm-unsafe-eval'" in policy and "unsafe-inline" not in policy
    page = client.get("/").text
    assert "style=" not in page and "onclick" not in page


def test_names_are_shown_as_text(client, session, lot):
    lot.cloth = "<script>alert(1)</script>"
    session.commit()
    assert "<script>alert(1)" not in client.get("/").text


def test_is_healthy(client):
    assert client.get("/healthz").json() == {"status": "ok", "model": "test-1"}


def test_the_page_about_the_model_works_with_and_without_results(client, test_settings):
    assert "for this version yet" in client.get("/model").text
    row = {"found": 0.8, "found_margin": [0.7, 0.9], "marks_right": 0.6, "names_shown": 0.7}
    row |= {"false_alarms_per_photo": 1.2, "shown_names_right": 0.95, "quiet_when_clean": 0.3}
    kinds = {"Hole": {"faults": 3, "found": 0.67, "named_right": None}}
    summary = {"photos": {"ours": 142}, "ours": row, "simple": row, "second_set": row}
    file = test_settings.reports_dir / "summary.json"
    file.write_text(json.dumps(summary | {"by_kind": kinds}), encoding="utf-8")
    page = client.get("/model").text
    assert "finds 80 of 100 faults" in page and "67%" in page and "test-1" in page
