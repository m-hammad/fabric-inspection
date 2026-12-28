"""Suppliers, lots, inspections, mending entries and corrections."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None

moment = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "suppliers",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(80), nullable=False, unique=True),
        sa.Column("city", sa.String(40), nullable=False),
    )
    op.create_table(
        "lots",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("number", sa.String(20), nullable=False, unique=True),
        sa.Column("supplier_id", sa.Integer, sa.ForeignKey("suppliers.id"), nullable=False),
        sa.Column("cloth", sa.String(80), nullable=False),
        sa.Column("rolls", sa.Integer, nullable=False),
        sa.Column("metres", sa.Integer, nullable=False),
        sa.Column("received_on", sa.Date, nullable=False),
        sa.CheckConstraint("rolls > 0", name="lots_rolls"),
        sa.CheckConstraint("metres > 0", name="lots_metres"),
    )
    op.create_table(
        "inspections",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("lot_id", sa.Integer, sa.ForeignKey("lots.id"), nullable=False),
        sa.Column("roll", sa.Integer, nullable=False),
        sa.Column("metre", sa.Numeric(6, 1), nullable=False),
        sa.Column("photo", sa.String(60), nullable=False),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("source", sa.String(10), nullable=False),
        sa.Column("inspector", sa.String(60), nullable=False),
        sa.Column("taken_at", moment, nullable=False),
        sa.Column("received_at", moment, nullable=False, server_default=sa.func.now()),
        sa.Column("model", sa.String(40), nullable=False),
        sa.Column("seconds", sa.Float, nullable=False),
        sa.Column("marks", JSONB, nullable=False),
        sa.CheckConstraint("source IN ('erp', 'phone')", name="inspections_source"),
        sa.CheckConstraint("roll > 0", name="inspections_roll"),
        sa.CheckConstraint("metre >= 0", name="inspections_metre"),
    )
    op.create_index("inspections_by_lot", "inspections", ["lot_id"])
    op.create_table(
        "mending_entries",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "inspection_id", sa.Uuid, sa.ForeignKey("inspections.id"), nullable=False, unique=True
        ),
        sa.Column("status", sa.String(10), nullable=False),
        sa.Column("kind", sa.String(40)),
        sa.Column("work", sa.String(10), nullable=False),
        sa.Column("created_at", moment, nullable=False, server_default=sa.func.now()),
        sa.Column("decided_by", sa.String(60)),
        sa.Column("decided_at", moment),
        sa.Column("mended_by", sa.String(60)),
        sa.Column("mended_at", moment),
        sa.CheckConstraint(
            "status IN ('draft', 'approved', 'mended', 'rejected')", name="entries_status"
        ),
        sa.CheckConstraint("work IN ('mend', 'clean', 'cut out', 'check')", name="entries_work"),
        sa.CheckConstraint(
            "status NOT IN ('approved', 'mended') OR (kind IS NOT NULL AND decided_by IS NOT NULL)",
            name="entries_decided",
        ),
        sa.CheckConstraint("(status = 'mended') = (mended_at IS NOT NULL)", name="entries_mended"),
    )
    op.create_index("entries_by_status", "mending_entries", ["status"])
    op.create_table(
        "corrections",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("inspection_id", sa.Uuid, sa.ForeignKey("inspections.id"), nullable=False),
        sa.Column("what", sa.String(12), nullable=False),
        sa.Column("old", sa.String(40)),
        sa.Column("new", sa.String(40)),
        sa.Column("outline", JSONB),
        sa.Column("made_by", sa.String(60), nullable=False),
        sa.Column("made_at", moment, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("what IN ('name', 'no fault', 'missed fault')", name="corrections_what"),
    )


def downgrade() -> None:
    for table in ("corrections", "mending_entries", "inspections", "lots", "suppliers"):
        op.drop_table(table)
