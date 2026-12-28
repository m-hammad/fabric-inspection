"""The tables. migrations/versions/ creates them; a test compares the two."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Numeric, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

STATUSES = ("draft", "approved", "mended", "rejected")
WORKS = ("mend", "clean", "cut out", "check")
# What a person can put right: the name, a mark where there is no fault, a fault nobody marked.
CORRECTIONS = ("name", "no fault", "missed fault")


def one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    pass


class Supplier(Base):
    __tablename__ = "suppliers"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    city: Mapped[str] = mapped_column(String(40))


class Lot(Base):
    """A delivery of cloth that is inspected and mended together."""

    __tablename__ = "lots"
    __table_args__ = (
        CheckConstraint("rolls > 0", name="lots_rolls"),
        CheckConstraint("metres > 0", name="lots_metres"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    number: Mapped[str] = mapped_column(String(20), unique=True)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"))
    cloth: Mapped[str] = mapped_column(String(80))
    rolls: Mapped[int]
    metres: Mapped[int]  # in the whole lot
    received_on: Mapped[date]

    supplier: Mapped[Supplier] = relationship(lazy="joined")

    @property
    def metres_per_roll(self) -> int:
        return round(self.metres / self.rolls)


class Inspection(Base):
    """One photo and what the model saw on it. Never changed afterwards."""

    __tablename__ = "inspections"
    __table_args__ = (
        CheckConstraint(one_of("source", ("erp", "phone")), name="inspections_source"),
        CheckConstraint("roll > 0", name="inspections_roll"),
        CheckConstraint("metre >= 0", name="inspections_metre"),
        Index("inspections_by_lot", "lot_id"),
    )

    # The phone makes the id, so that sending a photo twice can't create it twice.
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    lot_id: Mapped[int] = mapped_column(ForeignKey("lots.id"))
    roll: Mapped[int]
    metre: Mapped[Decimal] = mapped_column(Numeric(6, 1))
    photo: Mapped[str] = mapped_column(String(60))  # file name in the uploads folder
    width: Mapped[int]  # of the saved photo, in pixels
    height: Mapped[int]
    source: Mapped[str] = mapped_column(String(10))
    inspector: Mapped[str] = mapped_column(String(60))
    taken_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    model: Mapped[str] = mapped_column(String(40))  # which version of the model looked
    seconds: Mapped[float]
    marks: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)  # see fabric/inspector.py

    lot: Mapped[Lot] = relationship(lazy="joined")
    entry: Mapped[MendingEntry | None] = relationship(back_populates="inspection")


class MendingEntry(Base):
    """What the menders should do. The model drafts it, a person decides."""

    __tablename__ = "mending_entries"
    __table_args__ = (
        CheckConstraint(one_of("status", STATUSES), name="entries_status"),
        CheckConstraint(one_of("work", WORKS), name="entries_work"),
        # Approved work always names the fault and the person who decided.
        CheckConstraint(
            "status NOT IN ('approved', 'mended') OR (kind IS NOT NULL AND decided_by IS NOT NULL)",
            name="entries_decided",
        ),
        CheckConstraint("(status = 'mended') = (mended_at IS NOT NULL)", name="entries_mended"),
        Index("entries_by_status", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("inspections.id"), unique=True)
    status: Mapped[str] = mapped_column(String(10), default="draft")
    kind: Mapped[str | None] = mapped_column(String(40))  # None: not sure, a person must say
    work: Mapped[str] = mapped_column(String(10))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    decided_by: Mapped[str | None] = mapped_column(String(60))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mended_by: Mapped[str | None] = mapped_column(String(60))
    mended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    inspection: Mapped[Inspection] = relationship(back_populates="entry", lazy="joined")


class Correction(Base):
    """Where a person disagreed with the model. `fabric learn-from-corrections` reads these."""

    __tablename__ = "corrections"
    __table_args__ = (CheckConstraint(one_of("what", CORRECTIONS), name="corrections_what"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("inspections.id"))
    what: Mapped[str] = mapped_column(String(12))
    old: Mapped[str | None] = mapped_column(String(40))
    new: Mapped[str | None] = mapped_column(String(40))
    outline: Mapped[list[list[float]] | None] = mapped_column(JSONB)  # only for a missed fault
    made_by: Mapped[str] = mapped_column(String(60))
    made_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    inspection: Mapped[Inspection] = relationship(lazy="joined")
