"""Причина скрытия встречи. Повторное нажатие не создаёт вторую запись."""
import sqlalchemy as sa
from alembic import op

revision = "0014_event_hide"
down_revision = "0013_event_schedule"


def upgrade() -> None:
    op.add_column("interactions", sa.Column("reason", sa.String(24)))
    op.create_index(
        "uq_event_hide", "interactions", ["user_id", "event_id"],
        unique=True, postgresql_where=sa.text("action = 'hide'"),
    )


def downgrade() -> None:
    op.drop_index("uq_event_hide", table_name="interactions")
    op.drop_column("interactions", "reason")
