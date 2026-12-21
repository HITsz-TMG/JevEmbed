"""Offline contracts for the image-aware embedding adapters."""

import base64
import io
import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from conftest import ROOT, request
from jevembed import BackendError, JevEmbed, ModelConfig, ValidationError
from jevembed.backends.multimodal_embeddings import GemmaIndicBackend, GemmaRouterBackend, MetaEncoderBackend
from jevembed.backends.runtime import load_snapshot_module
from jevembed.server import create_app


ADAPTERS = (MetaEncoderBackend, GemmaRouterBackend, GemmaIndicBackend)


def config(cls, **kwargs):
    name = cls.repo.split("/")[-1]
    return replace(ModelConfig.load(ROOT / f"configs/{name}.yaml"), **kwargs)


def image(color):
    pil = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    with pil.new("RGB", (2, 2), color) as im:
        im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize("cls", ADAPTERS)
def test_offline_capabilities_and_preflight(cls):
    cfg = config(cls)
    backend = cls(config=cfg)
    client = JevEmbed(config=cfg, backend=backend)
    api = TestClient(create_app(client))
    caps = api.get("/v1/models").json()["data"][0]["input_capabilities"]
    assert caps["images"] and not caps["messages"]
    assert caps["max_images"] == (10 if cls is MetaEncoderBackend else 1)
    for kind in ("choice", "score", "noul"):
        body = dict(request(kind), model=cls.repo)
        assert client.explain(body)["model"] == cfg.model_id
        body["images"] = ["data:image/png;base64,YQ=="] * (caps["max_images"] + 1)
        assert api.post("/v1/systemone", json=body).status_code == 422
    with pytest.raises(ValidationError, match="distinct"):
        client.evaluate(request("choice", {"a": None, " a": None}))
    assert backend._model is None


@pytest.mark.parametrize("cls", ADAPTERS)
@pytest.mark.parametrize("overrides", [
    {"revision": "main"}, {"code_revision": "main"}, {"trust_remote_code": False},
    {"model_name_or_path": "other/repo"}, {"overflow_policy": "truncate"},
    {"max_input_tokens": 16385}, {"expected_dimension": 123},
])
def test_untrusted_or_incompatible_config_rejected_before_load(cls, overrides):
    with pytest.raises(ValidationError):
        JevEmbed(config=config(cls, **overrides))


class Encoder:
    """Minimal torch-style pre-hook interface with known unpadded lengths."""

    hook = None

    @contextmanager
    def register_forward_pre_hook(self, hook, *, with_kwargs):
        assert with_kwargs and self.hook is None
        self.hook = hook
        try:
            yield
        finally:
            self.hook = None

    def forward(self, lengths, *, packed=False):
        counts = SimpleNamespace(max=lambda: max(lengths), sum=lambda: sum(lengths))
        mask = SimpleNamespace(sum=lambda dim: counts)
        kwargs = {"seg": SimpleNamespace(ge=lambda v: mask)} if packed else {"attention_mask": mask}
        self.hook(self, (), kwargs)


def test_meta_image_order_candidate_cache_and_noul_polarity():
    cfg = config(MetaEncoderBackend, expected_dimension=None)
    backend = MetaEncoderBackend(config=cfg)
    client = JevEmbed(config=cfg, backend=backend)
    encoder, seen, opened = Encoder(), [], []

    def encode(rows, batch_size):
        vectors = []
        for row in rows:
            images = row["images"]
            opened.extend(images)
            seen.append(row["text"])
            red = images[0].getpixel((0, 0))[0] == 255 if images else row["text"] == "Yes"
            vectors.append([1, 0] if red else [0, 1])
        encoder.forward([3] * len(rows))
        return SimpleNamespace(tolist=lambda: vectors)

    backend._model = SimpleNamespace(model=encoder, encode=encode)
    backend._native = SimpleNamespace(
        render_state=lambda state: (state, "instruction"),
        parse_question=lambda name, spec: SimpleNamespace(
            instructions=spec["instructions"], options=("No", "Yes"), descriptions=()),
        decision_prompts=lambda text, task, options, descriptions, instruction:
            ({"text": text}, [{"text": opt, "images": []} for opt in options]))
    body = dict(request("noul"), images=[image("red"), image("blue")])
    first = client.evaluate(body)
    assert first["answers"]["q"]["noul"] > 0.99
    assert first["usage"]["input_tokens"] == 9
    assert client.evaluate(body)["usage"]["input_tokens"] == 0
    reverse = client.evaluate(dict(body, images=body["images"][::-1]))
    assert reverse["answers"]["q"]["noul"] < 0.01
    assert reverse["usage"]["input_tokens"] == 3
    assert seen == ["state", "Yes", "No", "state"]
    for im in opened:
        with pytest.raises(ValueError):
            im.getpixel((0, 0))


@pytest.mark.parametrize("kind,criteria", [
    ("choice", {str(i): None for i in range(27)}), ("score", ["low", "low "]), ("score", [" ", "high"]),
])
def test_meta_rejects_invalid_native_options(kind, criteria):
    with pytest.raises(ValidationError):
        JevEmbed(config=config(MetaEncoderBackend)).explain(request(kind, criteria))


def mixed():
    return {"state": {"audio": ["metadata"]}, "questions": {
        "c": {"type": "choice", "instructions": "Color?", "criteria": {"z": None, "a": "blue"}},
        "s": {"type": "score", "instructions": "Rate", "criteria": [{"label": "low"}, "high"]},
        "n": {"type": "noul", "instructions": "Red?", "criteria": {"true": "red", "false": "blue"}}}}


def check_mixed(response, tokens):
    assert response["usage"] == {"input_tokens": tokens, "output_tokens": 0}
    answers = response["answers"]
    assert answers["c"]["choice"] == "z"
    assert answers["s"]["legend"]["0"] == {"label": "low"}
    assert answers["s"]["score"] == pytest.approx(0.75)
    assert answers["n"]["noul"] == pytest.approx(0.8)


def test_router_single_image_usage_and_strict_answer_mapping():
    cfg = config(GemmaRouterBackend)
    backend = GemmaRouterBackend(config=cfg)
    text, vision = Encoder(), Encoder()
    answers = {
        "c": SimpleNamespace(kind="choice", probabilities={"a": 0.1, "z": 0.9}, label="a"),
        "s": SimpleNamespace(kind="score", probabilities={"0": 0.25, "1": 0.75}, expected_level=0),
        "n": SimpleNamespace(kind="noul", probabilities={"true": 0.8, "false": 0.2})}

    def decide(state, questions, *, images, tokenizer, include_question):
        assert json.loads(state) == mixed()["state"]
        assert questions["c"]["criteria"]["z"] == "z" and include_question
        assert tokenizer(["input"], truncation=True, max_length=2) == {"truncation": False}
        if images:
            assert images.getpixel((0, 0)) == (255, 0, 0)
            vision.forward([10])
        text.forward([3, 4])
        return answers

    backend._model = SimpleNamespace(encoder=text, _mm_backbone=vision, decide=decide,
                                     get_multimodal_backbone=lambda: (None, vision))
    backend._tokenizer = lambda texts, **kwargs: kwargs
    client = JevEmbed(config=cfg, backend=backend)
    check_mixed(client.evaluate(mixed()), 7)
    check_mixed(client.evaluate(dict(mixed(), images=[image("red")])), 17)
    for invalid in ({"a": 1}, {"z": 1, "a": 0, "extra": 0}, {"z": True, "a": 0},
                    {"z": 0.25, "a": 0.5}, {"z": float("nan"), "a": 0}):
        answers["c"].probabilities = invalid
        with pytest.raises(BackendError):
            client.evaluate(mixed())
        assert text.hook is None and vision.hook is None


def test_indic_criteria_packed_usage_and_dropped_questions():
    cfg = config(GemmaIndicBackend)
    backend = GemmaIndicBackend(config=cfg)
    encoder = Encoder()
    answers = [{"type": kind, "probs": probs, "dropped": False} for kind, probs in
               (("choice", [0.9, 0.1]), ("score", [0.25, 0.75]), ("noul", [0.8]))]

    def predict(state, questions, *, image):
        assert state == mixed()["state"]
        assert questions[0]["options"][0] == {"label": "z", "description": None}
        assert questions[1]["options"] == ["low", "high"]
        assert questions[2]["instructions"] == "Red? red"
        encoder.forward([8], packed=True)
        encoder.forward([5], packed=True)
        return answers

    backend._renderer = SimpleNamespace(
        render_level=lambda level: level["label"] if isinstance(level, dict) else level,
        render_noul_criteria=lambda text, criteria: text + " " + criteria["true"])
    backend._model = SimpleNamespace(model=encoder, predict=predict)
    client = JevEmbed(config=cfg, backend=backend)
    check_mixed(client.evaluate(mixed()), 13)
    answers[-1]["dropped"] = True
    with pytest.raises(ValidationError, match="exceeds"):
        client.evaluate(mixed())
    answers.pop()
    with pytest.raises(BackendError):
        client.evaluate(mixed())
    assert encoder.hook is None


def test_overflow_releases_hooks_and_image():
    cfg = config(GemmaIndicBackend, max_input_tokens=8)
    backend = GemmaIndicBackend(config=cfg)
    encoder, opened = Encoder(), []

    def predict(state, questions, *, image):
        opened.append(image)
        encoder.forward([9], packed=True)

    backend._model = SimpleNamespace(model=encoder, predict=predict)
    with pytest.raises(ValidationError, match="exceeds 8"):
        JevEmbed(config=cfg, backend=backend).evaluate(dict(request(), images=[image("red")]))
    assert encoder.hook is None
    with pytest.raises(ValueError):
        opened[0].getpixel((0, 0))


def test_snapshot_import_isolated_and_retryable(tmp_path):
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "__init__.py"
        path.write_text("from .data import name")
        with pytest.raises(ModuleNotFoundError):
            load_snapshot_module(path)
        (folder / "data.py").write_text(f"name = {name!r}")
        assert load_snapshot_module(path).name == name
