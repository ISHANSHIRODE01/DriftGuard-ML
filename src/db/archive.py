"""Persist promoted models in PostgreSQL and recover their local serving files."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zlib

from sqlalchemy import select

from src.artifacts import verify_bytes
from src.db.models import ModelArchive, ModelVersion


def archive(session, model):
    if session.get(ModelArchive, model.id) is not None:
        return
    path = Path(model.artifact_path)
    data = path.read_bytes()
    manifest = path.with_suffix(".json").read_bytes()
    verify_bytes(model, manifest, data)
    session.add(ModelArchive(model_id=model.id, manifest=manifest,
                             compressed=zlib.compress(data, level=1)))


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    os.replace(temp.name, path)


def restore_promoted(repo):
    root = Path(os.getenv("DG_ARTIFACTS", "artifacts"))
    root.mkdir(parents=True, exist_ok=True)
    with repo.session() as session:
        models = session.scalars(select(ModelVersion).where(ModelVersion.promoted_at.is_not(None)))
        for model in models:
            path = root / f"model_v{model.version}.joblib"
            if path.resolve() != Path(model.artifact_path).resolve():
                raise ValueError("DG_ARTIFACTS must match the original model directory")
            saved = session.get(ModelArchive, model.id)
            if saved is None:
                # Backfill older registries only from authenticated local files.
                archive(session, model)
                session.flush()
                continue
            data = zlib.decompress(saved.compressed)
            verify_bytes(model, saved.manifest, data)
            if not path.exists() or not path.with_suffix(".json").exists():
                atomic_write(path, data)
                atomic_write(path.with_suffix(".json"), saved.manifest)
                print(f"Restored verified model v{model.version} from database")
