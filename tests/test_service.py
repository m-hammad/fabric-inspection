from __future__ import annotations

from decimal import Decimal

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fabric.erp import service
from fabric.erp.schema import Base, Correction, Inspection, Lot, MendingEntry
from fabric.erp.seed import seed_lots
from fabric.erp.service import NotAllowed, Place
from tests.cloth import plain, with_stain
from tests.conftest import DarkSpots

pytestmark = pytest.mark.db
BY = "Sana, inspection"


def record(session: Session, lot: Lot, photo=None, model=None) -> Inspection:
    look = (model or DarkSpots()).look(with_stain(plain()) if photo is None else photo)
    place = Place(lot.id, 2, Decimal("14.5"))
    return service.record(
        session, place, look, photo="x.jpg", size=(320, 240), model="test-1", inspector=BY
    )


def corrections(session: Session) -> list[tuple[str, str | None, str | None]]:
    return [(c.what, c.old, c.new) for c in session.scalars(select(Correction))]


def test_the_tables_are_the_ones_the_code_expects(engine: Engine):
    with engine.connect() as connection:
        context = MigrationContext.configure(connection)
        assert compare_metadata(context, Base.metadata) == []


def test_a_fault_becomes_a_draft_that_waits(session: Session, lot: Lot):
    entry = record(session, lot).entry
    assert (entry.status, entry.kind, entry.work) == ("draft", "Oil Spot", "clean")
    assert entry.decided_by is None


def test_clean_cloth_makes_no_entry(session: Session, lot: Lot):
    assert record(session, lot, plain()).entry is None


def test_when_not_sure_the_draft_has_no_name(session: Session, lot: Lot):
    entry = record(session, lot, model=DarkSpots(certainty=0.55)).entry
    assert entry.kind is None and entry.work == "check"


def test_agreeing_is_not_a_correction(session: Session, lot: Lot):
    entry = record(session, lot).entry
    service.approve(session, entry.id, kind="Oil Spot", work="clean", by=BY)
    assert entry.status == "approved" and entry.decided_by == BY
    assert corrections(session) == []


def test_another_name_is_kept_with_the_old_and_the_new_value(session: Session, lot: Lot):
    entry = record(session, lot).entry
    service.approve(session, entry.id, kind="Hole", work="cut out", by=BY)
    assert entry.kind == "Hole"
    assert corrections(session) == [("name", "Oil Spot", "Hole")]


def test_naming_an_unsure_draft_is_worth_learning_from(session: Session, lot: Lot):
    entry = record(session, lot, model=DarkSpots(certainty=0.55)).entry
    service.approve(session, entry.id, kind="Hole", work="cut out", by=BY)
    assert corrections(session) == [("name", None, "Hole")]


def test_no_fault_after_all_and_then_the_real_one(session: Session, lot: Lot):
    inspection = record(session, lot)
    service.reject(session, inspection.entry.id, by=BY)
    assert inspection.entry.status == "rejected"
    box = [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]]
    service.add_missed(session, inspection.id, kind="Slub", outline=box, by=BY)
    assert (inspection.entry.status, inspection.entry.kind) == ("approved", "Slub")
    assert corrections(session) == [
        ("no fault", "Oil Spot", None),
        ("missed fault", None, "Slub"),
    ]


def test_a_box_drawn_by_a_person_replaces_the_wrong_marks(session: Session, lot: Lot):
    inspection = record(session, lot)
    assert service.outlines(session, inspection) == inspection.marks
    service.reject(session, inspection.entry.id, by="Sana")
    box = [[0.1, 0.1], [0.3, 0.1], [0.3, 0.2], [0.1, 0.2]]
    service.add_missed(session, inspection.id, kind="Slub", outline=box, by="Sana")
    assert service.outlines(session, inspection) == [{"outline": box, "sure": True}]


def test_a_decision_is_made_once(session: Session, lot: Lot):
    entry = record(session, lot).entry
    service.approve(session, entry.id, kind="Oil Spot", work="clean", by=BY)
    with pytest.raises(NotAllowed, match="already approved"):
        service.reject(session, entry.id, by=BY)


def test_only_approved_work_can_be_mended(session: Session, lot: Lot):
    entry = record(session, lot).entry
    with pytest.raises(NotAllowed, match="already draft"):
        service.mark_mended(session, entry.id, by=BY)


def test_the_database_itself_refuses_undecided_work(session: Session, lot: Lot):
    entry = record(session, lot).entry
    entry.status = "approved"  # around the rules, without a person's name
    with pytest.raises(IntegrityError, match="entries_decided"):
        session.flush()


@pytest.mark.parametrize(("roll", "metre"), [(0, 1), (7, 1), (1, -1), (1, 101)])
def test_a_place_outside_the_lot_is_refused(session: Session, lot: Lot, roll: int, metre: int):
    with pytest.raises(NotAllowed):
        service.check_place(session, Place(lot.id, roll, Decimal(metre)))


def test_the_report_lists_lots_until_everything_is_mended(session: Session, lot: Lot):
    first, second = record(session, lot).entry, record(session, lot).entry
    service.approve(session, first.id, kind="Oil Spot", work="clean", by=BY)
    (row,) = service.unmended_lots(session)
    assert (row.lot.number, row.drafts, row.to_mend) == (lot.number, 1, 1)
    service.mark_mended(session, first.id, by="Rubina, mending")
    service.reject(session, second.id, by=BY)
    assert service.unmended_lots(session) == []


def test_the_made_up_lots_are_always_the_same(session: Session):
    from datetime import date

    assert seed_lots(session, today=date(2026, 12, 23)) == 24
    numbers = [lot.number for lot in session.scalars(select(Lot).order_by(Lot.id))]
    assert numbers[0] == "L-2611-101" and len(set(numbers)) == 24
    assert seed_lots(session, today=date(2026, 12, 23)) == 0  # never twice


def test_entries_can_be_filtered(session: Session, lot: Lot):
    entry = record(session, lot).entry
    service.reject(session, entry.id, by=BY)
    assert service.entries(session, "draft") == []
    assert [e.id for e in service.entries(session, "rejected", lot.id)] == [entry.id]
    assert isinstance(service.entries(session)[0], MendingEntry)
