from alembic import op
from src.db.models import Base, ModelVersion, Decision, Observation, BaselineCheck

revision = "001"
down_revision = None


def upgrade():
    bind = op.get_bind()
    Base.metadata.create_all(bind)
    next(idx for idx in ModelVersion.__table__.indexes
         if idx.name == "uq_one_champion").create(bind, checkfirst=True)


def downgrade():
    op.drop_index("uq_one_champion", table_name="model_versions")
    for table in (Decision, Observation, BaselineCheck):
        table.__table__.drop(op.get_bind())
