import json
from datetime import datetime, timezone

p = r"C:\Users\govin\.cognito_agentcore_tokens.json"
try:
    t = json.loads(open(p, encoding="utf-8").read())
    exp = float(t.get("expires_at_utc", 0))
    now = datetime.now(timezone.utc).timestamp()
    print("expires_at:", exp)
    print("now:", now)
    print("expired:", now >= exp - 60)
    print("has access_token:", bool(t.get("access_token")))
except Exception as e:
    print("ERR:", e)
