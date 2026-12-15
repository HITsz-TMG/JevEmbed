"""Exercise shared backend policies through public requests, without weights."""

import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import io
import sys
import threading
from types import SimpleNamespace

import pytest

from conftest import ROOT, request
from jevembed import BackendError, JevEmbed, ModelConfig, ValidationError
from jevembed.backends.base import EmbeddingBatch, LocalModelBackend
from jevembed.backends.gemma_multimodal import GemmaMultimodalBackend
from jevembed.backends.http_decision import HTTPDecisionBackend
from jevembed.backends.runtime import resolve_snapshot
from jevembed.compiler import compile_native_request
from jevembed.media import image_capabilities, open_image_attachments
from jevembed.scoring import decision_response
from jevembed.server import create_app
from fastapi.testclient import TestClient


def png(color):
    Image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    with Image.new("RGB", (2, 2), color) as image:
        image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def multimodal_request():
    return {"state": "Compare both images.", "images": [png("red"), png("blue")], "questions": {
        "choice": {"type": "choice", "instructions": "Which order?",
                   "criteria": {"red_blue": "Red then blue", "blue_red": "Blue then red"}},
        "score": {"type": "score", "instructions": "Rate contrast.", "criteria": ["low", "high"]},
        "noul": {"type": "noul", "instructions": "Are they different?",
                 "criteria": {"true": "Different colors", "false": "Same color"}},
    }}


def test_custom_native_adapter_uses_shared_flow_without_model_name_dispatch():
    class NativeBackend:
        native_decisions = True
        input_capabilities = image_capabilities()
        prompt_diagnostics = {"renderer": "test_native_head"}

        def __init__(self):
            self.prepared = 0
            self.seen = []

        def compile_request(self, body, prompts):
            return compile_native_request(body, prompts, path="test_native", native_state=True,
                                          noul_labels=("false", "true"))

        def prepare(self):
            self.prepared += 1
            return {"revision": "test"}

        def evaluate(self, body, plans):
            self.seen.append(deepcopy(body))
            return decision_response(ModelConfig(model_id="new-native", backend="custom"), plans,
                                     {p.question_id: [0.2, 0.8] for p in plans}, 17)

    backend = NativeBackend()
    client = JevEmbed(backend=backend, model="new-native")
    body = multimodal_request()
    original = deepcopy(body)
    info = client.explain(body)
    assert backend.prepared == 0
    assert info["prompt_diagnostics"]["renderer"] == "test_native_head"
    assert info["prompt_diagnostics"]["vector_similarity_scoring"] is False
    result = client.evaluate_with_trace(body)
    assert result["response"]["answers"]["noul"]["noul"] == 0.8
    assert result["response"]["answers"]["score"]["score"] == 0.8
    assert result["trace"]["cache_owner"] == "native_decision_model"
    assert backend.seen == [original] and body == original
    body["state_format"] = "messages"
    body["state"] = [{"role": "user", "content": "Check these."}]
    with pytest.raises(ValidationError, match="does not support message states"):
        client.evaluate(body)
    assert backend.prepared == 1


@pytest.mark.parametrize("failure", [None, "capacity", "inference"])
def test_gemma_keeps_model_specific_head_and_releases_shared_images(failure):
    class CapacityError(Exception):
        pass

    cfg = ModelConfig.load(ROOT / "configs/embeddinggemma-2-multimodal-joint.yaml")
    backend = GemmaMultimodalBackend(config=cfg)
    seen = []

    def packs(record):
        seen.extend(record["images"])
        assert [image.getpixel((0, 0)) for image in seen] == [(255, 0, 0), (0, 0, 255)]
        if failure == "capacity":
            raise CapacityError("too many tokens")

    def decide(record):
        assert record["state"] == "Compare both images."
        if failure == "inference":
            raise RuntimeError("failed head")
        return {"answers": {qid: {"probabilities": values} for qid, values in {
            "choice": {"red_blue": 0.9, "blue_red": 0.1}, "score": {"0": 0.25, "1": 0.75},
            "noul": {"true": 0.8, "false": 0.2}}.items()}, "usage": {"input_tokens": 19}}

    backend._model = SimpleNamespace(encoder=SimpleNamespace(packs=packs), decide=decide)
    backend._schema = SimpleNamespace(render_external_questions=lambda questions: questions)
    backend._capacity_error = CapacityError
    client = JevEmbed(config=cfg, backend=backend)
    body = multimodal_request()
    original = deepcopy(body)
    if failure:
        from jevembed import BackendError

        error = ValidationError if failure == "capacity" else BackendError
        with pytest.raises(error, match="context exceeded|failed head"):
            client.evaluate(body)
    else:
        result = client.evaluate(body)
        assert result["answers"]["choice"]["choice"] == "red_blue"
        assert result["answers"]["score"]["score"] == 0.75
        assert result["answers"]["noul"]["noul"] == 0.8
        assert result["usage"] == {"input_tokens": 19, "output_tokens": 0}
    assert body == original
    for image in seen:
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))


def test_image_decoder_rejects_mime_mismatch_and_cleans_partial_batch(monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    valid = png("red")
    converted = []
    convert = Image.Image.convert

    def record_convert(image, *args, **kwargs):
        result = convert(image, *args, **kwargs)
        converted.append(result)
        return result

    monkeypatch.setattr(Image.Image, "convert", record_convert)
    wrong_mime = valid.replace("image/png", "image/jpeg")
    with pytest.raises(ValidationError, match="MIME type"):
        with open_image_attachments([valid, wrong_mime]):
            pytest.fail("Invalid image must not reach the encoder")
    assert len(converted) == 1
    with pytest.raises(ValueError, match="closed image"):
        converted[0].getpixel((0, 0))


def test_lazy_loading_is_shared_and_only_happens_once_for_concurrent_calls():
    class LocalBackend(LocalModelBackend):
        def __init__(self):
            super().__init__(config=ModelConfig())
            self.loads = 0

        def _load(self):
            self.loads += 1
            self._model = object()
            self.metadata = {"loaded": True}

    backend = LocalBackend()
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: backend.prepare(), range(12)))
    assert backend.loads == 1
    assert results == [{"loaded": True}] * 12


def test_snapshot_resolution_retains_revision_offline_and_file_selection(tmp_path, monkeypatch):
    observed = []

    def download(repo_id, **options):
        observed.append((repo_id, options))
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    cfg = ModelConfig(model_name_or_path="test/model", revision="pinned", local_files_only=True)
    assert resolve_snapshot(cfg, allow_patterns=["*.json"]) == tmp_path.resolve()
    assert observed == [("test/model", {"revision": "pinned", "local_files_only": True,
                                        "allow_patterns": ["*.json"]})]
    assert resolve_snapshot(replace(cfg, model_name_or_path=str(tmp_path))) == tmp_path.resolve()
    assert len(observed) == 1


def test_shared_capabilities_do_not_leak_between_model_declarations():
    first = image_capabilities(messages=True)
    second = image_capabilities()
    first["image_mime_types"].clear()
    assert second["image_mime_types"] == ["image/png", "image/jpeg", "image/webp"]
    assert second["messages"] is False


def test_kanana_compilation_retains_media_in_query_cache_identity():
    cfg = ModelConfig.load(ROOT / "configs/kanana-2-v-decide-3b-2611.yaml")
    client = JevEmbed(config=cfg)
    body = multimodal_request()
    original = deepcopy(body)
    before = client.explain(body)
    body["images"].reverse()
    after = client.explain(body)
    for old, new in zip(before["tasks"], after["tasks"], strict=True):
        assert old["inputs"][0]["text"] != new["inputs"][0]["text"]
        assert old["inputs"][1:] == new["inputs"][1:]
        assert all("base64" not in item["text"] for item in old["inputs"][1:])
    assert client.models()[0]["input_capabilities"]["messages"] is True
    assert body["questions"] == original["questions"]
    assert client._models[cfg.model_id].backend._model is None


def test_http_proxy_uses_remote_capabilities_and_preserves_native_scores(monkeypatch):
    cfg = ModelConfig.load(ROOT / "configs/embeddinggemma-2-multimodal-remote.yaml")
    backend = HTTPDecisionBackend(config=cfg)
    calls = []

    def remote(method, path, **kwargs):
        calls.append((method, path, kwargs))
        if path == "/models":
            return {"data": [{"id": cfg.model_name_or_path, "input_capabilities": image_capabilities()}]}
        return {"model": cfg.model_name_or_path, "answers": {
            "choice": {"type": "choice", "choice": "blue_red",
                       "probabilities": {"red_blue": 0.9, "blue_red": 0.1}, "confidence": 0.9},
            "score": {"type": "score", "probabilities": {"0": 0.25, "1": 0.75},
                      "score": 0.65, "legend": {"0": "low", "1": "high"}, "confidence": 0.75},
            "noul": {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 23, "output_tokens": 0}}

    monkeypatch.setattr(backend, "_call", remote)
    client = JevEmbed(config=replace(cfg, model_id="proxy"), backend=backend)
    body = multimodal_request()
    body["model"] = "proxy"
    assert client.models()[0]["input_capabilities"]["max_images"] == 10
    result = client.evaluate_with_trace(body)
    assert result["response"]["model"] == "proxy"
    assert result["response"]["answers"]["choice"]["choice"] == "red_blue"
    assert result["response"]["answers"]["score"]["score"] == 0.65
    assert result["response"]["usage"]["input_tokens"] == 23
    assert calls[1][2]["json"]["model"] == cfg.model_name_or_path
    assert calls[1][2]["json"]["images"] == body["images"]
    assert len(calls) == 2
    body["images"] *= 6
    with pytest.raises(ValidationError, match="10 images"):
        client.evaluate(body)
    assert len(calls) == 2


def test_offline_remote_gemma_does_not_block_kanana_model_listing_or_use(monkeypatch):
    from jevembed.backends.kanana_decide import KananaDecideBackend

    kanana_config = replace(ModelConfig.load(ROOT / "configs/kanana-2-v-decide-3b-2611.yaml"),
                            expected_dimension=2)
    kanana = KananaDecideBackend(config=kanana_config)

    def encode(items):
        return EmbeddingBatch([[1.0, float(index + 1)] for index, _ in enumerate(items)],
                              len(items), "test_tokens")

    monkeypatch.setattr(kanana, "encode", encode)
    monkeypatch.setattr(kanana, "prepare", lambda: {})
    client = JevEmbed(config=kanana_config, backend=kanana)

    gemma_config = ModelConfig.load(ROOT / "configs/embeddinggemma-2-multimodal-remote.yaml")
    gemma = HTTPDecisionBackend(config=gemma_config)

    def offline(*args, **kwargs):
        raise BackendError("Remote decision service failed: ConnectError")

    monkeypatch.setattr(gemma, "_call", offline)
    client.register(gemma_config, backend=gemma)
    app = TestClient(create_app(client))

    models = app.get("/v1/models")
    assert models.status_code == 200
    listed = {model["id"]: model for model in models.json()["data"]}
    assert set(listed) == {kanana_config.model_id, gemma_config.model_id}
    assert listed[gemma_config.model_id]["input_capabilities"] == {}
    assert listed[gemma_config.model_id]["input_capabilities_status"] == "unavailable"
    assert listed[kanana_config.model_id]["input_capabilities"]["images"] is True

    body = {**request("choice"), "model": kanana_config.model_id}
    result = app.post("/v1/systemone", json=body)
    assert result.status_code == 200, result.text
    assert result.json()["answers"]["q"]["type"] == "choice"


def test_gemma_capability_status_recovers_and_image_requests_resume(monkeypatch):
    cfg = ModelConfig.load(ROOT / "configs/embeddinggemma-2-multimodal-remote.yaml")
    backend = HTTPDecisionBackend(config=cfg)
    online = False
    calls = []

    def remote(method, path, **kwargs):
        calls.append((method, path, kwargs))
        if path == "/models":
            if not online:
                raise BackendError("Remote decision service failed: ConnectError")
            return {"data": [{"id": cfg.model_name_or_path, "input_capabilities": image_capabilities()}]}
        return {"answers": {"q": {"type": "choice", "probabilities": {"a": 0.8, "b": 0.2}}},
                "usage": {"input_tokens": 3, "output_tokens": 0}}

    monkeypatch.setattr(backend, "_call", remote)
    client = JevEmbed(config=cfg, backend=backend)
    app = TestClient(create_app(client))
    initially_offline = app.get("/v1/models").json()["data"][0]
    assert initially_offline["input_capabilities"] == {}
    assert initially_offline["input_capabilities_status"] == "unavailable"

    online = True
    body = {**request("choice"), "model": cfg.model_id}
    body["images"] = [png("red"), png("blue")]
    result = app.post("/v1/systemone", json=body)
    assert result.status_code == 200, result.text
    assert result.json()["answers"]["q"]["choice"] == "a"
    assert calls[-1][1] == "/systemone"
    assert calls[-1][2]["json"]["images"] == body["images"]

    refreshed = app.get("/v1/models").json()["data"][0]
    assert refreshed["input_capabilities_status"] == "available"
    assert refreshed["input_capabilities"]["images"] is True


def test_slow_remote_gemma_capability_lookup_does_not_block_kanana(monkeypatch):
    from jevembed.backends.kanana_decide import KananaDecideBackend

    kanana_config = replace(ModelConfig.load(ROOT / "configs/kanana-2-v-decide-3b-2611.yaml"),
                            expected_dimension=2)
    kanana = KananaDecideBackend(config=kanana_config)
    monkeypatch.setattr(kanana, "encode", lambda items: EmbeddingBatch(
        [[1.0, float(index + 1)] for index, _ in enumerate(items)], len(items), "test_tokens"))
    monkeypatch.setattr(kanana, "prepare", lambda: {})
    client = JevEmbed(config=kanana_config, backend=kanana)

    gemma_config = ModelConfig.load(ROOT / "configs/embeddinggemma-2-multimodal-remote.yaml")
    gemma = HTTPDecisionBackend(config=gemma_config)
    lookup_started, release_lookup = threading.Event(), threading.Event()

    def slow_remote(method, path, **kwargs):
        if path == "/models":
            lookup_started.set()
            if not release_lookup.wait(5):
                raise BackendError("Timed out waiting for test release")
            return {"data": [{"id": gemma_config.model_name_or_path,
                              "input_capabilities": image_capabilities()}]}
        return {"answers": {"q": {"type": "choice", "probabilities": {"a": 0.8, "b": 0.2}}},
                "usage": {"input_tokens": 3, "output_tokens": 0}}

    monkeypatch.setattr(gemma, "_call", slow_remote)
    client.register(gemma_config, backend=gemma)
    app = TestClient(create_app(client))
    gemma_body = {**request("choice"), "model": gemma_config.model_id}
    kanana_body = {**request("choice"), "model": kanana_config.model_id}

    with ThreadPoolExecutor(max_workers=2) as pool:
        remote_request = pool.submit(app.post, "/v1/systemone", json=gemma_body)
        assert lookup_started.wait(2)
        local_request = pool.submit(app.post, "/v1/systemone", json=kanana_body)
        try:
            local_result = local_request.result(timeout=2)
        finally:
            release_lookup.set()
        remote_result = remote_request.result(timeout=5)

    assert local_result.status_code == 200, local_result.text
    assert remote_result.status_code == 200, remote_result.text


@pytest.mark.parametrize("config_name", ["kanana-2-v-decide-3b-2611.yaml",
                                        "embeddinggemma-2-multimodal-joint.yaml"])
def test_text_requests_remain_supported_by_multimodal_adapters(config_name):
    cfg = ModelConfig.load(ROOT / "configs" / config_name)
    client = JevEmbed(config=cfg)
    info = client.explain(request())
    assert info["tasks"][0]["labels"] == ["a", "b"]
    assert info["model"] == cfg.model_id
