"""What the ERP does with a photo: record it, draft the mending entry, and let a person decide.

The model never decides anything. It fills in a draft; every draft waits until someone approves it,
changes it or says that there is no fault. Each disagreement is kept as a correction.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fabric.erp.schema import Correction, Inspection, Lot, MendingEntry
from fabric.faults import fault_kinds
from fabric.inspector import Look

# A share of the photo. A flat box shows nobody where the fault is, and training can't use it.
SMALLEST_BOX = 1e-5


class NotAllowed(ValueError):
    """The request doesn't fit the state of the entry or the lot. The text is for the user."""


@dataclass(frozen=True)
class Place:
    """Where on the cloth the photo was taken."""

    lot_id: int
    roll: int
    metre: Decimal


@dataclass(frozen=True)
class UnmendedLot:
    lot: Lot
    drafts: int
    to_mend: int
    oldest: datetime


def area_of(outline: Sequence[Sequence[float]]) -> float:
    """What the outline encloses, as a share of the photo (the shoelace formula)."""
    following = [*outline[1:], *outline[:1]]
    pairs = zip(outline, following, strict=True)
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in pairs)) / 2


def usual_work(kind: str | None) -> str:
    return fault_kinds()[kind].work if kind else "check"


def check_place(session: Session, place: Place) -> Lot:
    lot = session.get(Lot, place.lot_id)
    if lot is None:
        raise NotAllowed("This lot doesn't exist.")
    if not 1 <= place.roll <= lot.rolls:
        raise NotAllowed(f"Lot {lot.number} has rolls 1 to {lot.rolls}.")
    if not 0 <= place.metre <= lot.metres_per_roll:
        raise NotAllowed(f"A roll of lot {lot.number} is {lot.metres_per_roll} metres long.")
    return lot


def record(
    session: Session,
    place: Place,
    look: Look,
    *,
    photo: str,
    size: tuple[int, int],
    model: str,
    inspector: str,
    source: str = "erp",
    inspection_id: uuid.UUID | None = None,
    taken_at: datetime | None = None,
) -> Inspection:
    """Saves the photo's result and, if something is marked, a draft for the menders."""
    lot = check_place(session, place)
    inspection = Inspection(
        id=inspection_id or uuid.uuid4(),
        lot=lot,
        roll=place.roll,
        metre=place.metre,
        photo=photo,
        width=size[0],
        height=size[1],
        source=source,
        inspector=inspector,
        taken_at=taken_at or datetime.now(UTC),
        model=model,
        seconds=look.seconds,
        marks=look.marks,
    )
    if look.marks:
        first = look.marks[0]  # the largest one; the entry covers every mark on the photo
        kind = first["name"] if first["sure"] else None
        inspection.entry = MendingEntry(status="draft", kind=kind, work=usual_work(kind))
    session.add(inspection)
    session.flush()
    return inspection


def suggested_name(inspection: Inspection) -> str | None:
    """The name the app showed for this photo, if it was sure enough to show one."""
    first = next(iter(inspection.marks), None)
    return first["name"] if first and first["sure"] else None


def approve(session: Session, entry_id: int, *, kind: str, work: str, by: str) -> MendingEntry:
    entry = _entry(session, entry_id, "draft")
    if kind not in fault_kinds():
        raise NotAllowed("Choose what kind of fault it is.")
    suggested = suggested_name(entry.inspection)
    if entry.inspection.marks and kind != suggested:
        # The model named it differently, or wasn't sure: both are worth learning from.
        _correct(session, entry.inspection, "name", suggested, kind, by)
    entry.kind, entry.work, entry.status = kind, work, "approved"
    entry.decided_by, entry.decided_at = by, datetime.now(UTC)
    session.flush()
    return entry


def reject(session: Session, entry_id: int, *, by: str) -> MendingEntry:
    """The model marked something, but the cloth is fine."""
    entry = _entry(session, entry_id, "draft")
    _correct(session, entry.inspection, "no fault", suggested_name(entry.inspection), None, by)
    entry.status, entry.decided_by, entry.decided_at = "rejected", by, datetime.now(UTC)
    session.flush()
    return entry


def add_missed(
    session: Session,
    inspection_id: uuid.UUID,
    *,
    kind: str,
    outline: Sequence[Sequence[float]],
    by: str,
) -> MendingEntry:
    """A person shows a fault that the model didn't mark, or marked in the wrong place."""
    inspection = session.get(Inspection, inspection_id)
    if inspection is None:
        raise NotAllowed("This inspection doesn't exist.")
    entry = inspection.entry
    if entry is not None and entry.status != "rejected":
        raise NotAllowed("This photo already has a mending entry.")
    if kind not in fault_kinds():
        raise NotAllowed("Choose what kind of fault it is.")
    points = [[min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)] for x, y in outline]
    if not area_of(points) >= SMALLEST_BOX:  # written like this, it also refuses "not a number"
        raise NotAllowed("Draw a box around the fault first.")
    _correct(session, inspection, "missed fault", None, kind, by, points)
    if entry is None:
        entry = inspection.entry = MendingEntry()
    entry.status, entry.kind, entry.work = "approved", kind, usual_work(kind)
    entry.decided_by, entry.decided_at = by, datetime.now(UTC)
    session.flush()
    return entry


def outlines(session: Session, inspection: Inspection) -> list[dict[str, Any]]:
    """What to draw on the photo: the boxes that people drew, or else what the model marked."""
    drawn = session.scalars(
        select(Correction.outline)
        .where(Correction.inspection_id == inspection.id, Correction.what == "missed fault")
        .order_by(Correction.id)
    )
    return [{"outline": box, "sure": True} for box in drawn] or inspection.marks


def mark_mended(session: Session, entry_id: int, *, by: str) -> MendingEntry:
    entry = _entry(session, entry_id, "approved")
    entry.status, entry.mended_by, entry.mended_at = "mended", by, datetime.now(UTC)
    session.flush()
    return entry


def entries(session: Session, status: str | None = None, lot_id: int | None = None):
    query = select(MendingEntry).join(MendingEntry.inspection)
    if status:
        query = query.where(MendingEntry.status == status)
    if lot_id:
        query = query.where(Inspection.lot_id == lot_id)
    return session.scalars(query.order_by(MendingEntry.id.desc())).unique().all()


def unmended_lots(session: Session) -> list[UnmendedLot]:
    """Lots with faults that nobody has mended yet, the longest-waiting first."""
    waiting = MendingEntry.status.in_(("draft", "approved"))
    rows = session.execute(
        select(
            Inspection.lot_id,
            func.count().filter(MendingEntry.status == "draft"),
            func.count().filter(MendingEntry.status == "approved"),
            func.min(MendingEntry.created_at).label("oldest"),
        )
        .join(MendingEntry.inspection)
        .where(waiting)
        .group_by(Inspection.lot_id)
        .order_by("oldest")
    ).all()
    lots = {
        lot.id: lot
        for lot in session.scalars(select(Lot).where(Lot.id.in_([r.lot_id for r in rows])))
    }
    return [
        UnmendedLot(lots[lot], drafts, to_mend, oldest) for lot, drafts, to_mend, oldest in rows
    ]


def lots_by_date(session: Session) -> Sequence[Lot]:
    return session.scalars(select(Lot).order_by(Lot.received_on.desc(), Lot.id.desc())).all()


def days_waiting(since: datetime, today: date) -> int:
    return max(0, (today - since.astimezone().date()).days)


def _entry(session: Session, entry_id: int, needed: str) -> MendingEntry:
    # Locked, so that two people deciding at the same moment can't both succeed.
    entry = session.scalar(
        select(MendingEntry).where(MendingEntry.id == entry_id).with_for_update(of=MendingEntry)
    )
    if entry is None:
        raise NotAllowed("This mending entry doesn't exist.")
    if entry.status != needed:
        raise NotAllowed(f"This entry is already {entry.status}.")
    return entry


def _correct(
    session: Session,
    inspection: Inspection,
    what: str,
    old: str | None,
    new: str | None,
    by: str,
    outline: list[list[float]] | None = None,
) -> None:
    session.add(
        Correction(inspection=inspection, what=what, old=old, new=new, outline=outline, made_by=by)
    )
