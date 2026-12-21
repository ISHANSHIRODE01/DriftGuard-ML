import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from src.artifacts import key, verified
from src.db.repository import DriftRepository
from src.data.loader import load_elec2, make_batches
from src.pipeline.recovery import resume
from experiments.run_experiment import main as experiment


def main():
    key()
    command.upgrade(Config("alembic.ini"), "head")
    repo = DriftRepository()
    if repo.engine.dialect.name == "postgresql":
        from sqlalchemy import text
        with repo.engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(48139201)"))
            initialize(repo)
    else:
        initialize(repo)


def ensure_data():
    if not Path("data/elec2.csv").exists():
        from scripts.download_data import main as download
        download()


def initialize(repo):
    if not repo.get_champion():
        ensure_data()
        experiment()
    if repo.engine.dialect.name == "postgresql":
        from src.db.archive import restore_promoted
        restore_promoted(repo)
    expected = list(range(3, 31))
    if [row["batch_index"] for row in repo.timeline()] != expected:
        ensure_data()
        data = load_elec2()
        if len(data) != 45312:
            raise ValueError("Incomplete ELEC2 data")
        resume(repo, make_batches(data))
    if [row["batch_index"] for row in repo.timeline()] != expected:
        raise RuntimeError("Benchmark incomplete")
    print("Verified 28 of 28 benchmark batches", flush=True)
    verified(repo.get_champion(), load=True)
    print("Verified serving champion")


if __name__ == "__main__":
    main()
