import os,subprocess,threading,time,secrets
from urllib.request import urlopen
import uvicorn
from tests.test_operations import service
from src.api.app import app

def test_live(service,monkeypatch,tmp_path):
    key=secrets.token_urlsafe()
    monkeypatch.setenv("DG_API_KEY",key)
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=8019))
    thread=threading.Thread(target=server.run,daemon=True)
    thread.start()
    env=dict(os.environ,BETTER_AUTH_URL="http://127.0.0.1:3019",BETTER_AUTH_SECRET=secrets.token_urlsafe(48),DG_AUTH_SQLITE=str(tmp_path/"identity.db"),DG_AUTH_DATABASE_URL="",SMTP_URL="",GOOGLE_CLIENT_ID="test-id.apps.googleusercontent.com",GOOGLE_CLIENT_SECRET=secrets.token_urlsafe(),DG_MODE="live",DG_API_URL="http://127.0.0.1:8019",DG_API_KEY=key)
    web=subprocess.Popen(["node","node_modules/next/dist/bin/next","start","-H","127.0.0.1","-p","3019"],cwd="frontend",env=env)
    try:
        for _ in range(50):
            try:
                with urlopen("http://127.0.0.1:3019/healthz",timeout=1):break
            except OSError:time.sleep(.2)
        subprocess.run(["node","tests/live.mjs"],cwd="frontend",env=env,check=True)
    finally:
        web.terminate()
        web.wait()
        server.should_exit=True
        thread.join(5)