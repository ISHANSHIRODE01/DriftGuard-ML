import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from src.artifacts import key, verified
from src.db.repository import DriftRepository
from scripts.download_data import main as download
from experiments.run_experiment import main as experiment


def main():
    key()
    command.upgrade(Config("alembic.ini"), "head")
    repo = DriftRepository()
    if not repo.get_champion():
        if not Path("data/elec2.csv").exists():
            download()
        experiment()
    if repo.engine.dialect.name == "postgresql":
        from src.db.archive import restore_promoted
        restore_promoted(repo)
    verified(repo.get_champion(), load=True)
    print("Verified serving champion")


if __name__ == "__main__":
    main()
