"""A short HTTP benchmark. Python standard library only."""
import argparse
import concurrent.futures
import json
import math
import statistics
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--clients", type=int, default=2)
    args = parser.parse_args()
    if min(args.requests, args.clients) < 1:
        parser.error("requests and clients must be positive")
    base = args.url.rstrip("/")
    with urlopen(base + "/v2", timeout=5) as response:
        name = json.load(response)["name"]
    path = f"{base}/v2/models/{name}"
    with urlopen(path, timeout=5) as response:
        meta = json.load(response)
    tensor, = meta["inputs"]
    output = meta["outputs"][0]
    shape = [224 if dim == -1 else dim for dim in tensor["shape"]]
    payload = {"inputs": [{**tensor, "shape": shape, "data": [128] * math.prod(shape)}],
               "outputs": [{"name": output["name"]}]}
    data = json.dumps(payload, separators=(",", ":")).encode()

    def once(_):
        req = Request(path + "/infer", data=data, headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        try:
            with urlopen(req, timeout=60) as response:
                out, = json.load(response)["outputs"]
                if (out["shape"] != output["shape"] or len(out["data"]) != math.prod(output["shape"])
                        or not all(0 <= x <= 1 for x in out["data"])
                        or abs(sum(out["data"]) - 1) > 1e-5):
                    raise ValueError("invalid inference response")
        except (OSError, ValueError, KeyError) as error:
            return None, str(error)
        return (time.perf_counter() - start) * 1000, None

    _, error = once(0)  # Warm-up is outside the measurement.
    if error:
        raise SystemExit(error)
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        results = list(pool.map(once, range(args.requests)))
    elapsed = time.perf_counter() - start
    latencies = sorted(ms for ms, error in results if error is None)
    errors = [error for _, error in results if error]
    print(json.dumps({
        "requests": args.requests, "clients": args.clients, "successful": len(latencies),
        "errors": len(errors), "seconds": round(elapsed, 2), "rps": round(len(latencies) / elapsed, 2),
        "p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "p95_ms": round(latencies[math.ceil(0.95 * len(latencies)) - 1], 1) if latencies else None,
    }, indent=2))
    if errors:
        raise SystemExit(errors[0])


if __name__ == "__main__":
    main()
