"""Keep the auth provider's accounts that still have to be deleted there.

Revision: 0006
Revises: 0005

Decision record 0023, point 10. "Delete my data" and the signup cleanup write
one `provider_account_deletion` row per provider account to delete, holding
only the provider's id for it. The signup cleanup deletes the account at the
provider, then the row, and retries on the next run if the provider failed.

Two indexes on `pairing_request` let the cleanup find old requests, and the
requests of one provider account, without reading the whole table.
"""

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None

_TABLE = "provider_account_deletion"
_DUE_INDEX = "ix_provider_account_deletion_delete_after"
_PAIRING_TABLE = "pairing_request"
_EXPIRY_INDEX = "ix_pairing_request_expires_at"
_ACCOUNT_INDEX = "ix_pairing_request_provider_user_id"


def upgrade() -> None:
    """Create the table and the three indexes."""
    op.create_table(
        _TABLE,
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("provider_user_id", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("delete_after", sa.DateTime(timezone=True), nullable=False),
        sa.Column("failed_attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "provider", "provider_user_id", name="pk_provider_account_deletion"
        ),
        sa.CheckConstraint(
            "reason IN ('erased', 'never_linked')",
            name="ck_provider_account_deletion_reason_is_known",
        ),
    )
    op.create_index(_DUE_INDEX, _TABLE, ["delete_after"])
    op.create_index(_EXPIRY_INDEX, _PAIRING_TABLE, ["expires_at"])
    op.create_index(_ACCOUNT_INDEX, _PAIRING_TABLE, ["provider_user_id"])


def downgrade() -> None:
    """Drop the indexes and the table."""
    op.drop_index(_ACCOUNT_INDEX, table_name=_PAIRING_TABLE)
    op.drop_index(_EXPIRY_INDEX, table_name=_PAIRING_TABLE)
    op.drop_index(_DUE_INDEX, table_name=_TABLE)
    op.drop_table(_TABLE)
