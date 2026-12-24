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
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout, in seconds")
    args = parser.parse_args()
    if min(args.requests, args.clients) < 1:
        parser.error("requests and clients must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be positive and finite")
    base = args.url.rstrip("/")
    with urlopen(base + "/v2", timeout=args.timeout) as response:
        name = json.load(response)["name"]
    path = f"{base}/v2/models/{name}"
    with urlopen(path, timeout=args.timeout) as response:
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
            with urlopen(req, timeout=args.timeout) as response:
                out, = json.load(response)["outputs"]
                if (out["shape"] != output["shape"] or len(out["data"]) != math.prod(output["shape"])
                        or not all(0 <= x <= 1 for x in out["data"])
                        or abs(sum(out["data"]) - 1) > 1e-5):
                    raise ValueError("invalid inference response")
        except (OSError, ValueError, KeyError) as error:
            return None, str(error)
        seconds = time.perf_counter() - start
        if seconds > args.timeout:
            return None, f"request took {seconds:.3f}s (limit {args.timeout}s)"
        return seconds * 1000, None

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
        "errors": len(errors), "timeout_s": args.timeout, "seconds": round(elapsed, 2),
        "rps": round(len(latencies) / elapsed, 2),
        "p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "p95_ms": round(latencies[math.ceil(0.95 * len(latencies)) - 1], 1) if latencies else None,
        "max_ms": round(latencies[-1], 1) if latencies else None,
    }, indent=2))
    if errors:
        raise SystemExit(errors[0])


if __name__ == "__main__":
    main()
