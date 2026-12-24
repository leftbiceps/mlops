"""One-shot setup. Only this Job can write to the model volume."""
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

MODEL_SHA = "eef70310eb26bdbc70babb290ee3239599ea9aed406bade711e3d2693b9d20e8"
MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/resnet18_Opset17_torch_hub/resolve/"
    "e26d53a8739a8b3510a63423062a2eefd07673bd/resnet18_Opset17_torch_hub.onnx"
)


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
            with urlopen(MODEL_URL, timeout=10) as source, path.open("wb") as file:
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
    prepare_model(Path(os.environ["MODEL_PATH"]))
