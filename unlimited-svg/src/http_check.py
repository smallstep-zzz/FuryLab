"""fxbx serve <catalog id> -> wait ready -> good /predict, over-limit /predict (rejected), good /predict again."""
import json, subprocess, sys, time, urllib.request, os
ID, PORT = sys.argv[1], int(sys.argv[2])
env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
t0 = time.time()
srv = subprocess.Popen([sys.executable, "-m", "fxbx", "serve", ID, "--port", str(PORT), "--device", "1", "--report-dir", "rep"],
                       stdout=open("serve.log", "w"), stderr=subprocess.STDOUT, env=env)
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/predict", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return r.status, json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), time.time() - t
try:
    while "모델 서빙" not in open("serve.log").read():
        if srv.poll() is not None: raise SystemExit("serve exited: " + open("serve.log").read()[-2000:])
        time.sleep(5)
    while not json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status", timeout=30).read()).get("loaded"):
        if srv.poll() is not None: raise SystemExit("serve exited: " + open("serve.log").read()[-2000:])
        time.sleep(5)  # the page is up before the model finishes loading
    ready = time.time() - t0
    img = os.path.abspath("sample.png")
    rows = []
    for name, body in (("first", {"image": img, "max_new_tokens": 4096}), ("over_limit", {"image": img, "max_new_tokens": 32493}),
                       ("after_reject", {"image": img, "max_new_tokens": 4096})):
        code, res, s = post(body)
        rows.append({"request": name, "http": code, "seconds": round(s, 2),
                     "tokens": res.get("tokens"), "valid_xml": res.get("valid_xml"), "finished": res.get("finished"),
                     "per_token_ms": (res.get("timing_ms") or {}).get("per_token"), "error": (res.get("error") or {}).get("message", "")[:200]})
        if name == "first": open("result_first.svg", "w").write(res.get("svg", ""))
        print(rows[-1], flush=True)
    out = {"release": ID, "port": PORT, "command": f"fxbx serve {ID} --port {PORT}", "ready_s": round(ready, 1), "requests": rows}
    json.dump(out, open("http-acceptance.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
finally:
    srv.terminate(); srv.wait(60)
