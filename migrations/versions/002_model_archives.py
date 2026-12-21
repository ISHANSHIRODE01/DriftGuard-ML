"""Add durable model archives without changing existing registry rows."""
from alembic import op
from src.db.models import ModelArchive

revision = "002"
down_revision = "001"


def upgrade():
    ModelArchive.__table__.create(op.get_bind(), checkfirst=True)


def downgrade():
    ModelArchive.__table__.drop(op.get_bind(), checkfirst=True)
