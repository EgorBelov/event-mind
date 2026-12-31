"""Short-lived receipts for account changes confirmed in chat."""

import sqlalchemy as sa
from alembic import op

revision = "0021_agent_decisions"
down_revision = "0020_digest_delivery"


def upgrade() -> None:
    op.create_table(
        "agent_decisions",
        sa.Column(
            "user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("action_id", sa.String(64), primary_key=True),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("approved", sa.Boolean),
        sa.Column("result", sa.Text),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False, index=True),
    )


def downgrade() -> None:
    op.drop_table("agent_decisions")
