"""audit_events: a 'denied' phase for writes the action policy refused (story G2)

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-06
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The inline CHECK of 0003 got Postgres's default name.
    op.execute("ALTER TABLE audit_events DROP CONSTRAINT audit_events_phase_check")
    op.execute(
        "ALTER TABLE audit_events ADD CONSTRAINT audit_events_phase_check "
        "CHECK (phase IN ('started', 'succeeded', 'failed', 'denied'))"
    )


def downgrade() -> None:
    # The audit trail is append-only (P1): refuse rather than delete the denied rows.
    op.execute(
        "DO $$ BEGIN IF EXISTS (SELECT 1 FROM audit_events WHERE phase = 'denied') THEN "
        "RAISE EXCEPTION 'audit_events has denied rows; the audit trail is append-only, so 0005 is not downgraded'; "
        "END IF; END $$"
    )
    op.execute("ALTER TABLE audit_events DROP CONSTRAINT audit_events_phase_check")
    op.execute(
        "ALTER TABLE audit_events ADD CONSTRAINT audit_events_phase_check "
        "CHECK (phase IN ('started', 'succeeded', 'failed'))"
    )
