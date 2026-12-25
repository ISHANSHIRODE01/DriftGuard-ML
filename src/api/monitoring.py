"""One bounded monitoring snapshot per API process, refreshed off the request path."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import os
import threading
import time

from src.operations import status


class Monitor:
    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.current = None
        self.source = None
        self.last_access = float("-inf")

    def collect(self, repository):
        state = status(repository)
        snapshot = dict(state=state, fixed_share=state["fixed_share"],
                        timeline=repository.timeline(limit=120),
                        features=repository.most_drifted_features(),
                        models=repository.model_history(),
                        captured_at=datetime.now(timezone.utc).isoformat())
        old = self.current
        if old is None or old["state"]["alerts"] != state["alerts"]:
            logging.getLogger("uvicorn.error").info("Monitoring alerts changed: %s", state["alerts"])
        self.source = repository
        self.updated = time.monotonic()
        self.current = snapshot

    def read(self, repository):
        self.last_access = time.monotonic()
        # A refresh publishes a new dict without modifying the previous response.
        cached = self.current
        if (cached is not None and self.source is repository and
                self.last_access - self.updated <= self.interval * 2):
            return cached
        with self.lock:
            if (self.source is not repository or self.current is None or
                    self.last_access - self.updated > self.interval * 2):
                self.collect(repository)
            return self.current

    def invalidate(self):
        with self.lock:
            self.current = None

    def run(self):
        while not self.stop.wait(self.interval):
            # Avoid doing database work on idle or demo-only deployments.
            if self.source is None or time.monotonic() - self.last_access > 180:
                continue
            try:
                with self.lock:
                    self.collect(self.source)
            except Exception:
                logging.exception("Monitoring refresh failed")


@asynccontextmanager
async def lifespan(app):
    monitor = Monitor(max(5, int(os.getenv("DG_MONITOR_SECONDS", "30"))))
    app.state.monitor = monitor
    worker = threading.Thread(target=monitor.run, name="monitor", daemon=True)
    worker.start()
    try:
        yield
    finally:
        monitor.stop.set()
        worker.join(timeout=2)
