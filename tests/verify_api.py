import json
import random
import statistics
import time
import urllib.request
import urllib.parse

BASE = "http://127.0.0.1:8080"

def call(path, params=None, body=None, method=None):
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)

for attempt in range(60):
    try:
        stats = call("/stats")
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("Server not ready")

dims = stats["dims"]
assert dims == 16
assert "error" in call("/search", {"v": "1,2"})
rng = random.Random(42)
def vector():
    return [rng.uniform(-1, 1) for _ in range(dims)]

start = time.perf_counter()
for i in range(300):
    result = call("/insert", body={"metadata": f"ci-{i}", "category": "ci", "embedding": vector()})
    assert "id" in result
insert_ms = (time.perf_counter() - start) * 1000
assert call("/stats")["count"] == stats["count"] + 300
k = 5
algos = ["bruteforce", "kdtree", "hnsw"]
latencies = {a: [] for a in algos}
recalls = {a: [] for a in algos}
for _ in range(50):
    q = {"v": ",".join(map(str, vector())), "k": k, "metric": "cosine"}
    hits = {}
    for algo in algos:
        out = call("/search", {**q, "algo": algo})
        assert len(out["results"]) == k
        assert out["algo"] == algo
        hits[algo] = {x["id"] for x in out["results"]}
        assert len(hits[algo]) == k
    b = call("/benchmark", q)
    assert b["itemCount"] == stats["count"] + 300
    for algo in algos:
        latencies[algo].append(b[algo + "Us"])
        recalls[algo].append(len(hits[algo] & hits["bruteforce"]) / k)
item = call("/insert", body={"metadata": "delete-check", "category": "ci", "embedding": vector()})
assert call("/delete/" + str(item["id"]), method="DELETE")["ok"]
assert all(x["id"] != item["id"] for x in call("/items"))
print("PASS: invalid dimensions, insert, search, benchmark, delete")
print(f"Dataset: {stats['count'] + 300} vectors; dimensions: {dims}; queries: 50; k: {k}; cosine")
print(f"300 inserts via HTTP: {insert_ms:.2f} ms")
for algo in algos:
    print(f"{algo}: median internal latency {statistics.median(latencies[algo]):.2f} us; mean recall@5 {statistics.mean(recalls[algo]):.4f}")
print("Recall is measured against brute force; no minimum recall threshold is asserted.")
