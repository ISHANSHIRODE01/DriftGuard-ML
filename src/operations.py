import datetime as dt
from sqlalchemy import func, select, update

from src.artifacts import verified
from src.db.models import BaselineCheck, Decision, ModelVersion, Observation


def rollback(repo, version, reason):
    with repo.session() as s:
        model = s.scalar(select(ModelVersion).where(ModelVersion.version == version))
        if not model or model.is_champion or not model.promoted_at:
            raise ValueError("Select a previous champion")
        mid = model.id
    repo.promote(mid, "Rollback: " + reason)


def record_label(repo, uid, label):
    with repo.session() as s:
        updated = s.execute(update(Observation).where(
            Observation.id == uid, Observation.label.is_(None)
        ).values(label=label, received=dt.datetime.now(dt.timezone.utc)))
        if not updated.rowcount:
            row = s.get(Observation, uid)
            if not row:
                raise LookupError(uid)
            if row.label != label:
                raise ValueError("Conflicting label")


def status(repo):
    champion = repo.get_champion()
    try:
        digest = verified(champion)["sha256"] if champion else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        digest = None
    with repo.session() as s:
        pending, oldest = s.execute(select(func.count(), func.min(Observation.created))
            .where(Observation.label.is_(None))).one()
        latest = s.scalar(select(func.max(Observation.received)))
        accuracy = s.execute(select(Observation.version, func.count(),
            func.avg((Observation.label == Observation.prediction).cast(Observation.label.type)))
            .where(Observation.label.is_not(None)).group_by(Observation.version)).all()
        baseline = s.scalar(select(BaselineCheck).order_by(BaselineCheck.batch.desc()))
        history = s.scalars(select(Decision).order_by(Decision.id.desc()).limit(50)).all()
        alerts = []
        if not digest:
            alerts.append("Missing or invalid champion")
        if baseline and baseline.alert:
            alerts.append("Sustained drift against the initial reference")
        if oldest and dt.datetime.now(dt.timezone.utc) - oldest.replace(tzinfo=dt.timezone.utc) > dt.timedelta(days=1):
            alerts.append("Labels overdue by more than 24 hours")
        return dict(alerts=alerts, sha256=digest, pending=pending, oldest_pending=oldest,
                    latest_label=latest, fixed_share=baseline.share if baseline else None,
                    outcomes=[dict(version=v, count=n, accuracy=float(a)) for v,n,a in accuracy],
                    history=[dict(previous=d.previous, version=d.version, reason=d.reason,
                                  created=d.created) for d in history])
