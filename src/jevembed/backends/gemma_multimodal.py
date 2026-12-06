"""Pinned native joint decision head with EmbeddingGemma 2 visual inputs."""

import base64
import hashlib
import importlib
import importlib.util
import io
from pathlib import Path
import sys
import threading

from ..compiler import compile_request
from ..errors import BackendError, ValidationError
from ..media import image_source
from ..scoring import decision_response
from .runtime import resolve_device_dtype

CODE_REVISION = "f9074d686e0a324dd4832911c891af1cca654300"


def compile_multimodal_gemma_request(request, prompts):
    for question in request["questions"].values():
        if question["type"] == "choice" and len(question["criteria"]) < 2:
            raise ValidationError("Multimodal Gemma Choice requires at least two candidates")
    plans = compile_request({**request, "state": ""}, prompts)
    for plan in plans:
        plan.path = "native_gemma_multimodal_joint"
        if plan.kind == "noul":
            plan.labels = ["false", "true"]
    return plans


class GemmaMultimodalBackend:
    """Use the published joint member, with all images in the same encoder pass.

    This explicit variant does not load the checkpoint's long-text bi member.
    Oversized inputs fail before inference; neither images nor text are dropped.
    """

    input_capabilities = {"images": True, "messages": False, "max_images": 10,
                          "max_image_bytes": 10 * 1024 * 1024,
                          "image_mime_types": ["image/png", "image/jpeg", "image/webp"]}

    def __init__(self, *, config):
        if config.backend != "gemma_multimodal":
            raise ValidationError("GemmaMultimodalBackend requires backend=gemma_multimodal")
        if not config.trust_remote_code or config.code_revision != CODE_REVISION:
            raise ValidationError("Multimodal Gemma requires trust_remote_code and the reviewed code_revision")
        if config.revision != CODE_REVISION:
            raise ValidationError("Multimodal Gemma revision must match code_revision")
        if config.overflow_policy != "error":
            raise ValidationError("Multimodal Gemma requires overflow_policy=error to preserve every image")
        if config.attention_implementation not in (None, "sdpa"):
            raise ValidationError("Multimodal Gemma uses its native SDPA implementation")
        self.config = config
        self._model = self._schema = self._capacity_error = None
        self._lock = threading.RLock()
        self.metadata = {}

    def prepare(self):
        with self._lock:
            if self._model is None:
                self._load()
            return self.metadata

    def _load(self):
        try:
            import torch
            import transformers
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise BackendError("Install jevembed[gemma-multimodal] in a dedicated environment") from exc
        cfg = self.config
        device, dtype, _ = resolve_device_dtype(cfg, torch, reject_float16=True)
        native_dtype = "bfloat16" if device.startswith("cuda") else "float32"
        if dtype != native_dtype:
            raise ValidationError(f"Native Multimodal Gemma requires dtype={native_dtype} on {device}")
        limit = 8192 if cfg.max_input_tokens == "model_default" else cfg.max_input_tokens
        if limit > 8192:
            raise ValidationError("Multimodal Gemma context is at most 8192 tokens")
        if cfg.expected_dimension not in (None, 768):
            raise ValidationError("Multimodal Gemma embeddings have dimension 768")
        try:
            root = Path(cfg.model_name_or_path)
            if not root.is_dir():
                root = Path(snapshot_download(
                    cfg.model_name_or_path, revision=cfg.revision, local_files_only=cfg.local_files_only,
                    allow_patterns=["config.json", "gemma_decision/*.py", "joint/config.json",
                                    "joint/head.safetensors", "joint/backbone/*"]))
            root = root.resolve()
            # Relative imports stay inside a unique package; do not change sys.path.
            package = "_jevembed_gemma_mm_" + hashlib.sha256(str(root).encode()).hexdigest()[:16]
            if package not in sys.modules:
                spec = importlib.util.spec_from_file_location(
                    package, root / "gemma_decision/__init__.py",
                    submodule_search_locations=[str(root / "gemma_decision")])
                module = importlib.util.module_from_spec(spec)
                sys.modules[package] = module
                spec.loader.exec_module(module)
            typed = importlib.import_module(package + ".typed")
            schema = importlib.import_module(package + ".schema")
            capacity_error = importlib.import_module(package + ".backbone").CapacityError
            model = typed.load_typed_model(root / "joint", device=device,
                                           local_only=cfg.local_files_only, media_route="typed")
            model.backbone.max_tokens = limit
            # Enforce the configured limit before upstream's pooled fallback.
            model.encoder.windowed = False
            metadata = {"model_name_or_path": cfg.model_name_or_path, "requested_revision": cfg.revision,
                        "code_revision": cfg.code_revision, "variant": "joint", "device": device,
                        "dtype": dtype, "dimension": 768, "max_input_tokens": limit,
                        "remote_code_executed": True,
                        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted((root / "gemma_decision").glob("*.py"))},
                        "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
        except (BackendError, ValidationError):
            raise
        except Exception as exc:
            raise BackendError(f"Cannot load Multimodal Gemma joint checkpoint: {exc}") from exc
        self._model, self._schema, self._capacity_error = model, schema, capacity_error
        self.metadata = metadata

    def evaluate(self, request, plans):
        with self._lock:
            self.prepare()
            from PIL import Image, UnidentifiedImageError
            images = []
            try:
                for source in request.get("images", []):
                    uri = image_source(source)
                    declared, encoded = uri.split(",", 1)
                    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
                        expected = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
                        if expected.get(image.format) != declared[5:].split(";", 1)[0]:
                            raise ValidationError("Inline image format does not match its MIME type")
                        images.append(image.convert("RGB"))
                record = {"state": request["state"], "images": images,
                          "questions": self._schema.render_external_questions(request["questions"])}
                self._model.encoder.packs(record)
                response = self._model.decide(record)
                predictions = {qid: answer["probabilities"] for qid, answer in response["answers"].items()}
                return decision_response(self.config, plans, predictions, response["usage"]["input_tokens"])
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
                raise ValidationError("Cannot decode inline image data") from exc
            except self._capacity_error as exc:
                raise ValidationError(f"Multimodal Gemma context exceeded: {exc}") from exc
            except ValidationError:
                raise
            except Exception as exc:
                raise BackendError(f"Multimodal Gemma inference failed: {exc}") from exc
            finally:
                for image in images:
                    image.close()
