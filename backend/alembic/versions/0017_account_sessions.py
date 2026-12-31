"""Revoke sessions on password reset. Never merge existing OAuth identities."""
import sqlalchemy as sa
from alembic import op

revision = "0017_account_sessions"
down_revision = "0016_event_meaning"


def upgrade() -> None:
    op.add_column(
        "users", sa.Column("session_version", sa.Integer(), server_default="0", nullable=False)
    )
    op.create_unique_constraint("uq_users_oauth", "users", ["oauth_provider", "oauth_sub"])


def downgrade() -> None:
    op.drop_constraint("uq_users_oauth", "users", type_="unique")
    op.drop_column("users", "session_version")
