"""knowledge_chunks: the policy, template and runbook sections for retrieval (story P3)

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-28
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # env.py sets search_path to the app schema; pgvector's type lives in public (F2).
    # embedding has no fixed size and no ANN index: a few hundred chunks are scanned exactly in a millisecond.
    # Add HNSW (which needs vector(n)) when the corpus grows to tens of thousands of chunks.
    op.execute(
        """
        CREATE TABLE knowledge_chunks (
            id          text        PRIMARY KEY,
            doc         text        NOT NULL,
            kind        text        NOT NULL CHECK (kind IN ('policy', 'template', 'runbook')),
            title       text        NOT NULL,
            version     text        NOT NULL DEFAULT '',
            path        text        NOT NULL,
            section     text        NOT NULL,
            heading     text        NOT NULL,
            part        integer     NOT NULL CHECK (part > 0),
            content     text        NOT NULL,
            doc_hash    char(64)    NOT NULL,
            embedding   vector      NOT NULL,
            tsv         tsvector    GENERATED ALWAYS AS (
                            setweight(to_tsvector('english', heading), 'A') || setweight(to_tsvector('english', content), 'B')
                        ) STORED,
            ingested_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT knowledge_chunks_part_uq UNIQUE (doc, section, part)
        )
        """
    )
    op.execute("CREATE INDEX knowledge_chunks_tsv_idx ON knowledge_chunks USING gin (tsv)")
    op.execute("CREATE INDEX knowledge_chunks_doc_idx ON knowledge_chunks (doc)")
    op.execute("COMMENT ON TABLE knowledge_chunks IS 'P3: policy, template and runbook sections, full text + vector'")


def downgrade() -> None:
    op.execute("DROP TABLE knowledge_chunks")
