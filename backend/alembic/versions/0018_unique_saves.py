"""One active save. Never discard historical user signals during deployment."""
import sqlalchemy as sa
from alembic import op

revision = "0018_unique_saves"
down_revision = "0017_account_sessions"


def upgrade() -> None:
    op.execute(
        """DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM interactions WHERE action='save'
                   GROUP BY user_id,event_id HAVING count(*)>1) THEN
          RAISE EXCEPTION 'Duplicate saves. See docs/RELIABILITY.md before upgrading';
        END IF;
        END $$"""
    )
    op.create_index(
        "uq_event_save", "interactions", ["user_id", "event_id"], unique=True,
        postgresql_where=sa.text("action = 'save'"),
    )


def downgrade() -> None:
    op.drop_index("uq_event_save", table_name="interactions")
