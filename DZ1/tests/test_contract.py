"""Black-box checks. Start the container, then run python3 tests/test_contract.py."""
import gzip
import json
import math
import os
import random
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8080")


def http(path, payload=None, method=None):
    body = payload if isinstance(payload, bytes) else (
        json.dumps(payload, separators=(",", ":")).encode() if payload is not None else None
    )
    req = Request(BASE + path, data=body, method=method, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=60)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status, entries = http("/v2/repository/index", {}, "POST")
        assert status == 200 and entries
        cls.path = "/v2/models/" + entries[0]["name"]
        status, cls.meta = http(cls.path)
        assert status == 200
        cls.versioned = cls.path + "/versions/" + cls.meta["versions"][0]
        tensor, = cls.meta["inputs"]
        assert tensor["shape"] in ([1, 224, 224, 3], [1, -1, -1, 3])
        cls.tensor = {**tensor, "shape": [1, 224, 224, 3]}
        cls.output = cls.meta["outputs"][0]
        assert cls.output == {"name": "probabilities", "shape": [1, 1000], "datatype": "FP32"}

    def test_metadata_and_health(self):
        self.assertIn("model_repository_index", http("/v2")[1]["extensions"])
        self.assertEqual(http(self.versioned), (200, self.meta))
        for path in ["/v2/health/live", "/v2/health/ready", self.path + "/ready", self.versioned + "/ready"]:
            with self.subTest(path=path):
                self.assertEqual(http(path)[0], 200)

    def test_generated_inputs_match_metadata(self):
        shape = self.tensor["shape"]
        self.assertEqual(self.tensor["datatype"], "UINT8")
        rng = random.Random(18)
        data = [rng.randrange(256) for _ in range(math.prod(shape))]
        nested = data
        for size in reversed(shape[1:]):
            nested = [nested[i:i + size] for i in range(0, len(nested), size)]
        predictions = []
        for path, values in ((self.path, data), (self.versioned, nested)):
            payload = {"id": "фото-18", "inputs": [{**self.tensor, "data": values}],
                       "outputs": [{"name": self.output["name"]}]}
            status, body = http(path + "/infer", payload)
            self.assertEqual(status, 200, body)
            self.assertEqual((body["id"], body["model_name"], body["model_version"]),
                             (payload["id"], self.meta["name"], self.meta["versions"][0]))
            out, = body["outputs"]
            self.assertEqual({key: out[key] for key in self.output}, self.output)
            self.assertEqual(len(out["data"]), math.prod(out["shape"]))
            self.assertTrue(all(0 <= p <= 1 for p in out["data"]))
            self.assertAlmostEqual(sum(out["data"]), 1, places=5)
            predictions.append(out["data"])
        self.assertLess(max(abs(a - b) for a, b in zip(*predictions)), 1e-5)

    def test_validation(self):
        pixels = [0] * math.prod(self.tensor["shape"])
        valid = {**self.tensor, "data": pixels}
        cases = [
            b"{", [], {}, {"inputs": []}, {"inputs": [valid, valid]},
            {"id": 42, "inputs": [valid]}, {"inputs": [valid], "outputs": [{"name": "unknown"}]},
            {"inputs": [valid], "parameters": {"x": []}},
        ]
        changes = [{"shape": [1]}, {"shape": [True, 224, 224, 3]}, {"datatype": "FP32"},
                   {"name": "other"}, {"data": [1]}, {"data": [[1, 2]]}]
        changes.extend({"data": [bad, *pixels[1:]]} for bad in (-1, 256, True, 1.5, "0"))
        cases.extend({"inputs": [{**valid, **change}]} for change in changes)
        for i, payload in enumerate(cases):
            with self.subTest(case=i):
                status, error = http(self.path + "/infer", payload)
                self.assertEqual(status, 400)
                self.assertIsInstance(error["error"], str)
        self.assertEqual(http(self.path + "/infer", b" " * (4 * 1024**2 + 1))[0], 413)
        self.assertEqual(http(self.path + "/versions/404")[0], 404)
        self.assertEqual(http("/v2/models/missing/infer", {})[0], 404)
        self.assertEqual(http("/v2/health/ready")[0], 200)

    def test_malformed_tensors(self):
        # Use the live signature as a seed. Keep this reproducible on both platforms.
        rng = random.Random(2026)
        path = self.versioned + "/infer"
        valid = {**self.tensor, "data": [0] * math.prod(self.tensor["shape"])}
        for index in range(40):
            bad = rng.choice([None, False, -1, 0.25, "1", {"x": []}, [None], [], 2**60])
            field = rng.choice(["shape", "name", "datatype", "data", "parameters"])
            tensor = {**valid, field: bad}
            with self.subTest(index=index, field=field):
                status, body = http(path, {"inputs": [tensor]})
                self.assertEqual(status, 400)
                self.assertIsInstance(body["error"], str)
        for raw in (b"\xff", b'{"id":NaN}', b"[" * 1500, b'{"inputs":null}'):
            self.assertEqual(http(path, raw)[0], 400)
        self.assertEqual(http(self.path + "/ready")[0], 200)

    def test_outputs_and_version(self):
        tensor = {**self.tensor, "data": [0] * math.prod(self.tensor["shape"])}
        path = self.path + "/infer"
        for outputs in ([{"name": []}], [None], [self.output, self.output]):
            self.assertEqual(http(path, {"inputs": [tensor], "outputs": outputs})[0], 400)
        status, prediction = http(path, {"inputs": [tensor]})
        self.assertEqual(status, 200)
        self.assertEqual(prediction["model_version"], self.meta["versions"][0])
        self.assertEqual([v["name"] for v in prediction["outputs"]],
                         [v["name"] for v in self.meta["outputs"]])
        if len(self.meta["outputs"]) > 1:
            scores, label = prediction["outputs"]
            self.assertEqual(label["data"], [max(range(1000), key=scores["data"].__getitem__)])
            tensor.update(shape=[1, 1, 1, 3], data=[0, 0, 0])
            status, body = http(path, {"inputs": [tensor], "outputs": [{"name": "class_id"}]})
            self.assertEqual(status, 200)
            self.assertEqual(body["outputs"], [label])

    def test_mobile_photo(self):
        # RGB crop captured from the browser demo for the CC0 photo static/chelsea.png.
        fixture = Path(__file__).parent / "fixtures/chelsea.rgb.gz"
        data = list(gzip.decompress(fixture.read_bytes()))
        status, response = http(self.path + "/infer", {"inputs": [{**self.tensor, "data": data}]})
        self.assertEqual(status, 200, response)
        scores = response["outputs"][0]["data"]
        top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
        self.assertEqual(set(top), {281, 282, 285})  # tabby, tiger cat, Egyptian cat
        self.assertGreater(sum(scores[i] for i in top), 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
