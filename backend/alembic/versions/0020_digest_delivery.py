"""One delivery per account, UTC period and channel."""

import sqlalchemy as sa
from alembic import op

revision = "0020_digest_delivery"
down_revision = "0019_outbox_claims"


def upgrade() -> None:
    op.create_table(
        "digest_delivery",
        sa.Column(
            "user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("period", sa.String(24), primary_key=True),
        sa.Column("channel", sa.String(16), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
      IF EXISTS (SELECT 1 FROM digest_delivery) THEN
        RAISE EXCEPTION 'Archive delivery history before downgrade';
      END IF;
    END $$""")
    op.drop_table("digest_delivery")
