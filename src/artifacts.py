"""Authenticate the exact bytes before deserializing any model."""
import hashlib
import hmac
import io
import json
import os
from pathlib import Path

import joblib
import sklearn

from src.data.loader import FEATURES


def key():
    secret = os.environ.get("DG_SIGNING_KEY", "")
    if len(secret) < 32:
        raise ValueError("Set DG_SIGNING_KEY to a random secret of at least 32 characters")
    return secret.encode()


def signature(meta):
    return hmac.digest(key(), json.dumps(meta, sort_keys=True).encode(), "sha256").hex()


def sign(path, version, rows):
    meta = dict(version=version, features=FEATURES, schema=1, training_rows=rows,
                sklearn=sklearn.__version__, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    meta["mac"] = signature(meta)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")


def verified(model, load=False):
    path = Path(model.artifact_path)
    return verify_bytes(model, path.with_suffix(".json").read_bytes(), path.read_bytes(), load)


def verify_bytes(model, manifest, data, load=False):
    meta = json.loads(manifest)
    mac = meta.pop("mac")
    if not hmac.compare_digest(signature(meta), mac):
        raise ValueError("Invalid manifest")
    if (meta["version"] != model.version or meta["schema"] != 1
            or meta["features"] != FEATURES or meta["sklearn"] != sklearn.__version__
            or meta["training_rows"] != model.n_train_rows
            or hashlib.sha256(data).hexdigest() != meta["sha256"]):
        raise ValueError("Incompatible or damaged artifact")
    if not load:
        return meta
    estimator = joblib.load(io.BytesIO(data))
    if list(estimator.feature_names_in_) != FEATURES or list(estimator.classes_) != [0, 1]:
        raise ValueError("Incompatible estimator")
    return estimator
