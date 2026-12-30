"""Сохранять темы неполных анонсов без изменения существующих строк."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0015_raw_semantics"
down_revision = "0014_event_hide"


def upgrade() -> None:
    op.add_column("raw_events", sa.Column("semantic_topics", JSONB(), nullable=True))


def downgrade() -> None:
    # Старые версии не распознают новый статус. Не теряем результаты при откате.
    op.execute(
        "DO $$ BEGIN IF EXISTS (SELECT 1 FROM raw_events WHERE status = 'incomplete' "
        "OR semantic_topics IS NOT NULL) THEN RAISE EXCEPTION "
        "'Archive and resolve incomplete annotations before downgrade'; END IF; END $$"
    )
    op.drop_column("raw_events", "semantic_topics")
