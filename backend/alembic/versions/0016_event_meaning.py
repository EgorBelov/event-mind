"""Optional experimental profile. No backfill."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0016_event_meaning"
down_revision = "0015_raw_semantics"


def upgrade() -> None:
    op.add_column("events", sa.Column("meaning", JSONB(), nullable=True))


def downgrade() -> None:
    op.execute(
        "DO $$ BEGIN IF EXISTS (SELECT 1 FROM events WHERE meaning IS NOT NULL) "
        "THEN RAISE EXCEPTION 'Archive event profiles before downgrade'; END IF; END $$"
    )
    op.drop_column("events", "meaning")
