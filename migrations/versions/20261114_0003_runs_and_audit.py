"""runs and audit_events: the run ledger and the append-only audit trail of writes (story P1)

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-14

LangGraph's checkpoint tables are not here: ``python -m release_copilot.persistence.setup`` creates them with the
library's own ``.setup()`` (``make migrate`` runs both), so they follow the library's versions, not ours.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE runs (
            run_id        text        PRIMARY KEY,
            release       text        NOT NULL,
            attempt       integer     NOT NULL CHECK (attempt > 0),
            thread_id     text        NOT NULL UNIQUE,
            scenario      text,
            status        text        NOT NULL CHECK (status IN ('running', 'waiting', 'succeeded', 'failed')),
            resumes       integer     NOT NULL DEFAULT 0 CHECK (resumes >= 0),
            started_at    timestamptz NOT NULL DEFAULT now(),
            updated_at    timestamptz NOT NULL DEFAULT now(),
            finished_at   timestamptz,
            total_tokens  bigint      NOT NULL DEFAULT 0 CHECK (total_tokens >= 0),
            cost_usd      numeric(12, 6),
            outcome       jsonb       NOT NULL DEFAULT '{}'::jsonb,
            error_type    text,
            trace_id      text,
            CONSTRAINT runs_attempt_uq UNIQUE (release, attempt)
        )
        """
    )
    op.execute("COMMENT ON TABLE runs IS 'P1: one row per run of a release; a projection of the checkpoints, for reporting'")

    op.execute(
        """
        CREATE TABLE audit_events (
            id              bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            call_id         text        NOT NULL,
            phase           text        NOT NULL CHECK (phase IN ('started', 'succeeded', 'failed')),
            run_id          text        NOT NULL,
            thread_id       text        NOT NULL,
            actor           text        NOT NULL,
            tool            text        NOT NULL,
            arguments_hash  char(64)    NOT NULL,
            evidence_ids    text[]      NOT NULL DEFAULT '{}',
            approval_ref    text,
            result          jsonb,
            writes          integer     CHECK (writes >= 0),
            error_type      text,
            at              timestamptz NOT NULL,
            recorded_at     timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT audit_events_phase_uq UNIQUE (call_id, phase)
        )
        """
    )
    # No foreign key to runs: the audit trail must outlive (and never block on) the run ledger.
    op.execute("CREATE INDEX audit_events_run_idx ON audit_events (run_id, id)")
    op.execute(
        """
        CREATE FUNCTION audit_events_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            -- No percent-sign placeholder: SQLAlchemy and psycopg would read it as a parameter marker.
            RAISE EXCEPTION USING MESSAGE = 'audit_events is append-only (' || TG_OP || ' refused)', ERRCODE = 'insufficient_privilege';
        END
        $$
        """
    )
    op.execute(
        "CREATE TRIGGER audit_events_no_change BEFORE UPDATE OR DELETE ON audit_events "
        "FOR EACH ROW EXECUTE FUNCTION audit_events_append_only()"
    )
    op.execute(
        "CREATE TRIGGER audit_events_no_truncate BEFORE TRUNCATE ON audit_events "
        "FOR EACH STATEMENT EXECUTE FUNCTION audit_events_append_only()"
    )
    op.execute("COMMENT ON TABLE audit_events IS 'P1: every write to an enterprise system, write-ahead; append-only (triggers)'")


def downgrade() -> None:
    op.execute("DROP TABLE audit_events")
    op.execute("DROP FUNCTION audit_events_append_only()")
    op.execute("DROP TABLE runs")
