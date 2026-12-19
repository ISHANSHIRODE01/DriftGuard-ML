from alembic import context
from src.db.repository import get_engine

engine = get_engine()
try:
    with engine.begin() as connection:
        context.configure(connection=connection)
        context.run_migrations()
finally:
    engine.dispose()
