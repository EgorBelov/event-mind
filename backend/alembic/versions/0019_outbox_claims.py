"""Fence outbox workers by attempt number."""
import sqlalchemy as sa
from alembic import op

revision = "0019_outbox_claims"
down_revision = "0018_unique_saves"


def upgrade() -> None:
    op.add_column("outbox", sa.Column("attempt", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("outbox", sa.Column("available_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
      IF EXISTS (SELECT 1 FROM outbox WHERE status IN ('reserved','sending','uncertain')) THEN
        RAISE EXCEPTION 'Resolve outbox deliveries before downgrade';
      END IF;
    END $$""")
    op.drop_column("outbox", "available_at")
    op.drop_column("outbox", "attempt")
