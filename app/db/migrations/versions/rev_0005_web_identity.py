"""Keep the auth provider's account that each user signed up with.

Revision: 0005
Revises: 0004

Decision record 0023. A link between an Instagram account and a verified email
writes one `web_identity` row: one per user, and one user per provider account.
The email stays with the provider; only the provider's id for the account is
kept. The row is deleted with its user.
"""

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None

_TABLE = "web_identity"


def upgrade() -> None:
    """Create the table with its two unique keys."""
    op.create_table(
        _TABLE,
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("provider_user_id", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_web_identity"),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["user.id"],
            name="fk_web_identity_user_id_user",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("user_id", name="uq_web_identity_user_id"),
        sa.UniqueConstraint(
            "provider", "provider_user_id", name="uq_web_identity_provider_provider_user_id"
        ),
    )


def downgrade() -> None:
    """Drop the table."""
    op.drop_table(_TABLE)
