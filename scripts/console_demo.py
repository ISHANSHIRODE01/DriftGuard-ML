"""Start the built Next dashboard with an isolated read-only ELEC2 demo."""
import os
import secrets
import subprocess
import sys
import time
from urllib.request import urlopen
from pathlib import Path

if __name__ == "__main__":
    folder = Path(".local").resolve()
    folder.mkdir(exist_ok=True)
    secret = folder / "account-secret"
    if not secret.exists():
        with secret.open("x") as out:
            out.write(secrets.token_urlsafe(48))
    env = dict(os.environ, BETTER_AUTH_SECRET=secret.read_text().strip(),
               BETTER_AUTH_URL="http://127.0.0.1:3000", DG_AUTH_DATABASE_URL="",
               DG_AUTH_SQLITE=str(folder / "accounts.db"), DG_API_KEY=secrets.token_urlsafe(32),
               DG_MODE="demo", DG_API_URL="http://127.0.0.1:8012",
               DATABASE_URL="sqlite:///:memory:", NEXT_TELEMETRY_DISABLED="1")
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.app:app",
                            "--host", "127.0.0.1", "--port", "8012"], env=env)
    try:
        for _ in range(100):
            if api.poll() is not None:
                raise RuntimeError("Demo API exited during startup")
            try:
                with urlopen(env["DG_API_URL"] + "/livez", timeout=1):
                    break
            except OSError:
                time.sleep(.2)
        else:
            raise RuntimeError("Demo API startup timed out")
        subprocess.run(["node", "node_modules/next/dist/bin/next", "start",
                        "-H", "127.0.0.1"], cwd="frontend", env=env, check=True)
    finally:
        api.terminate()
        api.wait()