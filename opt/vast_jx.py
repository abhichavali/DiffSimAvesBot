"""Run shell commands on a vast.ai box through its Jupyter server, for when both ssh endpoints are dead (gpu-box skill).
Env: JX_URL (the box's trycloudflare.com Jupyter tunnel: `vastai logs <id>`, the URL whose /api/status?token= answers
200), JX_TOK (`vastai show instance <id> --raw` -> jupyter_token).
    uv run --no-project --with websocket-client --with requests python opt/vast_jx.py 'cmd'   # stdout+stderr, its exit code
    ... opt/vast_jx.py --put LOCAL REMOTE | --get REMOTE LOCAL     # contents API, base64; REMOTE is relative to / (no lead /)
Long jobs: launch them detached on the box (setsid nohup ... &), as over ssh."""
import base64, json, os, sys, uuid, requests, websocket
U, T = os.environ["JX_URL"].rstrip("/"), os.environ["JX_TOK"]
H = {"Authorization": f"token {T}"}
if sys.argv[1] == "--put":
    data = base64.b64encode(open(sys.argv[2], "rb").read()).decode()
    r = requests.put(f"{U}/api/contents/{sys.argv[3].lstrip('/')}", headers=H, timeout=600,
                     json={"type": "file", "format": "base64", "content": data})
    print(r.status_code, r.text[:200]); sys.exit(r.status_code >= 300)
if sys.argv[1] == "--get":                                   # --get REMOTE LOCAL
    r = requests.get(f"{U}/api/contents/{sys.argv[2].lstrip('/')}", headers=H, params={"format": "base64", "type": "file"}, timeout=600)
    r.raise_for_status(); open(sys.argv[3], "wb").write(base64.b64decode(r.json()["content"])); print("got", sys.argv[3]); sys.exit(0)
kid = os.environ.get("JX_KID") or requests.post(f"{U}/api/kernels", headers=H, json={"name": "python3"}, timeout=60).json()["id"]
ws = websocket.create_connection(f"{U.replace('https', 'wss')}/api/kernels/{kid}/channels?token={T}", timeout=900)
code = ("import subprocess as s; p = s.run(%r, shell=True, executable='/bin/bash', stdout=s.PIPE, stderr=s.STDOUT, text=True);"
        "print(p.stdout[-20000:]); print('__RC__', p.returncode)") % sys.argv[1]
mid = uuid.uuid4().hex
ws.send(json.dumps({"header": {"msg_id": mid, "msg_type": "execute_request", "username": "", "session": uuid.uuid4().hex, "version": "5.3"},
                    "parent_header": {}, "metadata": {}, "channel": "shell",
                    "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False}}))
out, rc = [], 1
while True:
    m = json.loads(ws.recv())
    if m.get("parent_header", {}).get("msg_id") != mid:
        continue
    if m["msg_type"] == "stream":
        out.append(m["content"]["text"])
    elif m["msg_type"] == "error":
        out.append("\n".join(m["content"]["traceback"]))
    elif m["msg_type"] == "status" and m["content"]["execution_state"] == "idle":
        break
txt = "".join(out)
if "__RC__" in txt:
    txt, rc = txt.rsplit("__RC__", 1); rc = int(rc.strip() or 1)
print(txt.rstrip()); requests.delete(f"{U}/api/kernels/{kid}", headers=H, timeout=30) if not os.environ.get("JX_KID") else None
sys.exit(rc)
