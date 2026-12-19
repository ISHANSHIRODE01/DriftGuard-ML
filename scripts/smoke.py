import os
import httpx

with httpx.Client(base_url="http://127.0.0.1:8011",
                  headers={"X-API-Key":os.environ["DG_API_KEY"]}, timeout=15) as client:
    for path in ("/health","/livez","/readyz","/operations"):
        client.get(path).raise_for_status()
    result = client.post("/predict",json={"records":[dict(
        nswprice=.05,nswdemand=.42,vicprice=.003,vicdemand=.42,
        transfer=.41,period=.5,day=3)]}).raise_for_status().json()
    print("Serving version",result["model_version"])
    assert result["predictions"][0]["prediction_id"]
    httpx.get("http://127.0.0.1:8511/_stcore/health").raise_for_status()
