"""Exercise the submitted manifests in a fresh namespace of the current cluster."""
import json
import secrets
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "check.yaml").read_text())
NAMESPACE = "dz2-test-" + secrets.token_hex(4)
CONTEXT = subprocess.check_output(["kubectl", "config", "current-context"], text=True).strip()
KUBE = ["kubectl", "--context", CONTEXT, "-n", NAMESPACE]
DEPLOYMENT = "deployment/" + CFG["deployment"]
SERVICE = "service/" + CFG["service"]
PORT = CFG["port"]
REQUEST = (ROOT / CFG["request"]).read_bytes()


def kubectl(*args, body=None, timeout=180):
    return subprocess.check_output([*KUBE, *args], input=body, timeout=timeout).decode().strip()


def resource(kind):
    return json.loads(kubectl("get", kind, "-o", "json"))


def wait_rollout(name=DEPLOYMENT):
    print(kubectl("rollout", "status", name, "--timeout=150s").splitlines()[-1])


@contextmanager
def forward(target):
    with subprocess.Popen(
        [*KUBE, "port-forward", "--address=127.0.0.1", target, f":{PORT}"],
        text=True, stdout=subprocess.PIPE,
    ) as process:
        try:
            line = process.stdout.readline()
            if not line.startswith("Forwarding from "):
                raise RuntimeError(f"Unable to forward {target}: {line}")
            yield "http://" + line.split()[2]
        finally:
            process.terminate()


def http(base, path, body=None):
    request = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def check_version(model, version):
    update = CFG["update"]
    with forward(SERVICE) as base:
        server = http(base, update["metadata_path"])
        assert server["name"] == model and server[update["field"]] == version, server
        meta = http(base, CFG["metadata_path"].format(model_name=model))
        assert meta["name"] == model and meta["versions"] == [version.split(".")[0]], meta
        prediction = http(base, CFG["inference_path"].format(model_name=model), REQUEST)
        assert prediction["model_name"] == model and prediction["model_version"] in meta["versions"]
        assert len(prediction["outputs"][0]["data"]) == 1000
    print(f"Service port-forward: {model} {version}, metadata and inference OK")


def check_database():
    db = CFG["database"]
    body = (ROOT / db["request"]).read_bytes()
    path = CFG["inference_path"].format(model_name=CFG["model_name"])

    def sql(statement):
        result = kubectl("exec", "deployment/" + db["host"], "--", "psql", "-v",
                         "ON_ERROR_STOP=1", "-U", "postgres", "-d", db["name"], "-c", statement)
        assert result == "UPDATE 1", result

    def predict(base):
        scores = http(base, path, body)["outputs"][0]["data"]
        return max(range(len(scores)), key=scores.__getitem__)

    with forward(SERVICE) as base:
        before = predict(base)
        try:
            sql(db["update_sql"])
            after = predict(base)
        finally:
            sql(db["restore_sql"])
        restored = predict(base)
    print(f"PostgreSQL camera features: {before} -> {after} -> {restored}")
    assert before == restored == db["expected_class_before"] and after == db["expected_class_after"]


def ready_pods():
    listing = json.loads(kubectl("get", "pods", "-l", "app=inference", "-o", "json"))
    return [pod["metadata"]["name"] for pod in listing["items"]
            if not pod["metadata"].get("deletionTimestamp") and
            any(c["type"] == "Ready" and c["status"] == "True" for c in pod["status"]["conditions"])]


def wait_count(count, exclude=None, autoscaler=None):
    deadline = time.monotonic() + CFG["hpa"]["timeout_seconds"]
    while time.monotonic() < deadline:
        pods = ready_pods()
        matched = len(pods) == count and exclude not in pods and resource(DEPLOYMENT)["spec"]["replicas"] == count
        if matched and autoscaler:
            status = resource(autoscaler)["status"]
            matched = status.get("currentReplicas") == status.get("desiredReplicas") == count
        if matched:
            print(f"{count} Ready: {', '.join(pods)}")
            return pods
        time.sleep(3)
    raise TimeoutError(kubectl("get", "hpa,pods"))


def check_pod(pod, model_path):
    # Compare file identity across Pod recreation and verify the actual kernel mount flags.
    inspect = """
import hashlib, json, os, sys
path = os.environ['MODEL_PATH']
assert path == sys.argv[1]
mount = next(line.split() for line in open('/proc/mounts') if line.split()[1] == '/models')
assert 'ro' in mount[3].split(',')
with open(path, 'rb') as file:
    print(hashlib.file_digest(file, 'sha256').hexdigest(), os.stat(path).st_mtime_ns)
"""
    signature = kubectl("exec", pod, "-c", CFG["container"], "--", "python", "-c", inspect, model_path)
    with forward("pod/" + pod) as base:
        path = CFG["inference_path"].format(model_name=CFG["model_name"])
        assert http(base, path, REQUEST)["outputs"][0]["shape"] == [1, 1000]
    return signature


def check_recovery():
    model_path = resource("configmap/inference-config")["data"]["MODEL_PATH"]
    job = resource("job/model-download")["status"]["completionTime"]
    pods = wait_count(2)
    first, second = [check_pod(pod, model_path) for pod in pods]
    assert first == second
    kubectl("delete", "pod", pods[0], "--wait=false")
    current = wait_count(2, exclude=pods[0])
    replacement = next(p for p in current if p not in pods)
    assert first == check_pod(replacement, model_path)
    assert resource("job/model-download")["status"]["completionTime"] == job
    print("Both replicas and replacement used the same read-only weights:", first)


def check_rollouts():
    update = CFG["update"]
    for model in ["renamed-resnet", CFG["model_name"]]:
        patch = json.dumps({"data": {"MODEL_NAME": model}})
        kubectl("patch", "configmap/inference-config", "--type=merge", "-p", patch)
        kubectl("rollout", "restart", DEPLOYMENT)
        wait_rollout()
        check_version(model, update["before"])
    kubectl("set", "image", DEPLOYMENT, CFG["container"] + "=" + update["image"])
    wait_rollout()
    check_version(CFG["model_name"], update["after"])
    kubectl("rollout", "undo", DEPLOYMENT)
    wait_rollout()
    check_version(CFG["model_name"], update["before"])


def check_dns_and_hpa():
    hpa = CFG["hpa"]
    name = "hpa/" + hpa["name"]
    wait_count(hpa["min_replicas"])
    # The client is a separate Pod. Each request opens a new connection through ClusterIP.
    client = """
from concurrent.futures import ThreadPoolExecutor
import json, sys, time
from urllib.request import Request, urlopen
base, clients, duration = sys.argv[1:]
with urlopen(base + '/v2', timeout=10) as response:
    model = json.load(response)['name']
print('DNS OK:', base, model, flush=True)
endpoint = base + '/v2/models/' + model + '/infer'
shape = [1, 224, 224, 3]
tensor = dict(name='image', datatype='UINT8', shape=shape, data=[128] * (224 * 224 * 3))
data = json.dumps({'inputs': [tensor]}, separators=(',', ':')).encode()
until = time.monotonic() + int(duration)
def send(worker):
    first = True
    while time.monotonic() < until:
        req = Request(endpoint, data=data, headers={'Content-Type':'application/json'})
        with urlopen(req, timeout=30) as response:
            assert len(json.load(response)['outputs'][0]['data']) == 1000
        if first:
            print('inference OK', worker, flush=True)
            first = False
with ThreadPoolExecutor(int(clients)) as pool:
    list(pool.map(send, range(int(clients))))
"""
    image = resource(DEPLOYMENT)["spec"]["template"]["spec"]["containers"][0]["image"]
    kubectl("run", "dns-load", "--restart=Never", "--image=" + image, "--command", "--", "python",
            "-c", client, f"http://{CFG['service']}:{PORT}", str(hpa["clients"]), str(hpa["timeout_seconds"]))
    try:
        wait_count(hpa["max_replicas"], autoscaler=name)
        logs = kubectl("logs", "dns-load")
        print(logs, kubectl("get", name), sep="\n")
        assert "DNS OK" in logs and "inference OK" in logs
    finally:
        kubectl("delete", "pod/dns-load", "--grace-period=2")
    wait_count(hpa["min_replicas"], autoscaler=name)
    print(kubectl("get", name))


def main():
    print(f"Context: {CONTEXT}, temporary namespace: {NAMESPACE}")
    assert kubectl("auth", "can-i", "*", "*", "--all-namespaces") == "yes"
    kubectl("create", "namespace", NAMESPACE)
    try:
        kubectl("apply", "-f", str(ROOT / "k8s"))
        kubectl("wait", "--for=condition=complete", "job/model-download", "--timeout=600s", timeout=615)
        print(kubectl("logs", "job/model-download"))
        wait_rollout()
        wait_rollout("deployment/feature-store")
        check_version(CFG["model_name"], CFG["update"]["before"])
        check_database()
        check_recovery()
        check_rollouts()
        check_dns_and_hpa()
        print("PASS")
    except Exception:
        print(kubectl("get", "pods,jobs,pvc,hpa"))
        print(kubectl("get", "events", "--sort-by=.lastTimestamp")[-3000:])
        raise
    finally:
        subprocess.run(["kubectl", "--context", CONTEXT, "delete", "namespace", NAMESPACE,
                        "--wait=false"], check=True, timeout=30)


if __name__ == "__main__":
    main()
