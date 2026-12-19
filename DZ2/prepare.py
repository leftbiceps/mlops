"""One-shot setup. Only this Job can write to the model volume or provision the Secret."""
import base64
import hashlib
import json
import os
import secrets
import shutil
import ssl
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

TOKEN_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
MODEL_SHA = "eef70310eb26bdbc70babb290ee3239599ea9aed406bade711e3d2693b9d20e8"
MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/resnet18_Opset17_torch_hub/resolve/"
    "e26d53a8739a8b3510a63423062a2eefd07673bd/resnet18_Opset17_torch_hub.onnx"
)


def provision_secret():
    namespace = (TOKEN_DIR / "namespace").read_text().strip()
    url = f"https://kubernetes.default.svc/api/v1/namespaces/{namespace}/secrets/inference-db"
    context = ssl.create_default_context(cafile=str(TOKEN_DIR / "ca.crt"))
    headers = {"Authorization": "Bearer " + (TOKEN_DIR / "token").read_text().strip()}
    with urlopen(Request(url, headers=headers), context=context, timeout=10) as response:
        secret = json.load(response)
    # Preserve pre-provisioned values and use optimistic concurrency on a Job retry.
    existing = secret.get("data", {})
    generated = {}
    for key in ("password", "admin-password"):
        if not existing.get(key):
            generated[key] = base64.b64encode(secrets.token_bytes(32)).decode()
    if generated:
        patch = {
            "metadata": {"resourceVersion": secret["metadata"]["resourceVersion"]},
            "stringData": generated,
        }
        headers["Content-Type"] = "application/merge-patch+json"
        request = Request(url, method="PATCH", data=json.dumps(patch).encode(), headers=headers)
        with urlopen(request, context=context, timeout=10):
            pass


def valid(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == MODEL_SHA


def prepare_model(target):
    if target.is_file() and valid(target):
        print("Verified existing model on PVC")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / "resnet18.onnx"
        try:
            with urlopen(MODEL_URL, timeout=20) as source, path.open("wb") as file:
                shutil.copyfileobj(source, file)
            print("Downloaded model from Hugging Face")
        except OSError:
            print("Hugging Face unavailable, using the same weights from the pinned DZ1 image")
            shutil.copyfile("/app/model/resnet18.onnx", path)
        if not valid(path):
            raise RuntimeError("Unexpected ResNet-18 SHA-256")
        path.chmod(0o444)
        path.replace(target)
    print(f"Published {target} with sha256:{MODEL_SHA}")


if __name__ == "__main__":
    provision_secret()
    prepare_model(Path(os.environ["MODEL_PATH"]))
