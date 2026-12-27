"""Точность даты, смещение и окончание события."""
import sqlalchemy as sa
from alembic import op

revision = "0013_event_schedule"
down_revision = "0012_user_profiles_skill_gaps"


def upgrade() -> None:
    op.add_column("events", sa.Column("end_at", sa.DateTime(timezone=True)))
    op.add_column("events", sa.Column("utc_offset_minutes", sa.Integer()))
    op.add_column("events", sa.Column("date_only", sa.Boolean(), nullable=False,
                                      server_default=sa.false()))
    op.add_column("events", sa.Column("date_text", sa.String(256), nullable=False,
                                      server_default=""))
    # До v4 нормализатор записывал дату как полночь UTC. Не трогаем
    # импортированные точные времена и строки, не совпадающие с этой датой.
    op.execute("""
        UPDATE events SET date_only = true, utc_offset_minutes = CASE
            WHEN city = 'vladivostok' THEN 600
            WHEN city IN ('novosibirsk', 'tomsk') THEN 420
            WHEN city IN ('ekb', 'chelyabinsk', 'ufa', 'perm') THEN 300
            WHEN city = 'samara' THEN 240
            ELSE 180 END
        WHERE start_at IS NOT NULL AND (start_at AT TIME ZONE 'UTC')::time = time '00:00'
          AND date = to_char(start_at AT TIME ZONE 'UTC', 'YYYY-MM-DD')
          AND (prompt_version IS NULL OR prompt_version IN
               ('normalizer-v1', 'normalizer-v2', 'normalizer-v3'))
    """)
    op.execute("""
        UPDATE events SET start_at = start_at - utc_offset_minutes * interval '1 minute'
        WHERE date_only
    """)


def downgrade() -> None:
    op.execute("""
        UPDATE events SET start_at = start_at + utc_offset_minutes * interval '1 minute'
        WHERE date_only
    """)
    for name in ("date_text", "date_only", "utc_offset_minutes", "end_at"):
        op.drop_column("events", name)
