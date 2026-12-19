"""Launch isolated local services with persistent, randomly generated secrets."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

root = Path(".local")
root.mkdir(exist_ok=True)
keys = root / "keys.json"
if not keys.exists():
    with keys.open("x") as out:
        json.dump({k:secrets.token_urlsafe(32) for k in
                   ("DG_API_KEY","DG_ADMIN_KEY","DG_SIGNING_KEY")},out,indent=2)
os.environ.update(json.loads(keys.read_text()), DATABASE_URL="sqlite:///.local/monitor.db",
                  DG_ARTIFACTS=".local/models", DG_API_URL="http://127.0.0.1:8011")
cmd = [sys.executable, "-m"]
subprocess.run(cmd+["scripts.bootstrap","--out",".local/reports"], check=True)
api = subprocess.Popen(cmd+["uvicorn","src.api.app:app","--port","8011"])
try:
    subprocess.run(cmd+["streamlit","run","dashboard/app.py","--server.headless=true",
                        "--server.address=127.0.0.1","--server.port=8511",
                        "--browser.gatherUsageStats=false"], check=True)
finally:
    api.terminate()
    api.wait()
