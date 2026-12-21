"""Pinned image-aware encoders. Token counts include media and repeated forwards."""

import importlib
import json
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

from ..compiler import compile_candidate_request, compile_native_request
from ..errors import BackendError, ValidationError
from ..media import image_capabilities, open_image_attachments
from ..scoring import decision_response
from ..serialization import serialize, serialize_for_mode
from .base import EmbeddingBatch, EmbeddingInput, LocalModelBackend
from .runtime import load_snapshot_module, resolve_device_dtype, resolve_snapshot


def _validate_questions(request):
    for qid, question in request["questions"].items():
        if not question["instructions"] or not serialize(question["instructions"]).strip():
            raise ValidationError(f"{qid}: instructions must be nonempty")
        if question["type"] == "choice":
            labels = [key.strip() for key in question["criteria"]]
            if len(labels) < 2 or not all(labels) or len(set(labels)) != len(labels):
                raise ValidationError(f"{qid}: Choice requires at least two distinct nonempty labels")


class _MultimodalBackend(LocalModelBackend):
    """Share loading policy and media/usage handling across native runtimes."""

    def __init__(self, *, config):
        if config.backend != self.backend:
            raise ValidationError(f"Expected backend={self.backend}")
        if config.model_name_or_path != self.repo and not Path(config.model_name_or_path).is_dir():
            raise ValidationError(f"Expected {self.repo} or its trusted local snapshot")
        if not config.trust_remote_code or config.code_revision != self.revision or config.revision != self.revision:
            raise ValidationError(f"{self.backend} requires trust_remote_code and pinned revision and code_revision")
        if config.overflow_policy != "error" or config.attention_implementation not in (None, "sdpa"):
            raise ValidationError(f"{self.backend} requires overflow_policy=error and native SDPA")
        if config.expected_dimension not in (None, self.dimension):
            raise ValidationError(f"{self.backend} requires dimension {self.dimension}")
        self.limit = self.context if config.max_input_tokens == "model_default" else config.max_input_tokens
        if self.limit > self.context:
            raise ValidationError(f"{self.backend} supports at most {self.context} tokens")
        super().__init__(config=config)

    def _load(self):
        try:
            import torch
            import transformers

            device, dtype, torch_dtype = resolve_device_dtype(self.config, torch, reject_float16=True)
            root = resolve_snapshot(self.config, allow_patterns=self.files)
            model = self._load_checkpoint(root, device, torch_dtype)
        except (BackendError, ValidationError):
            raise
        except ImportError as exc:
            raise BackendError(f"Install jevembed[multimodal-embeddings] in a dedicated environment: {exc}") from exc
        except Exception as exc:
            raise BackendError(f"Cannot load {self.backend}: {exc}") from exc
        self.metadata = {"model_name_or_path": self.config.model_name_or_path, "requested_revision": self.revision,
                         "code_revision": self.revision, "remote_code_executed": True, "device": device,
                         "dtype": dtype, "dimension": self.dimension, "max_input_tokens": self.limit,
                         "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
        self._model = model

    @contextmanager
    def _count_tokens(self, *modules):
        # Measure the actual unpadded sequences after each native processor expands
        # image placeholders. The caller holds the model lock for the hook lifetime.
        total = 0

        def count(module, args, kwargs):
            nonlocal total
            mask = kwargs["seg"].ge(0) if "seg" in kwargs else kwargs["attention_mask"]
            lengths = mask.sum(-1)
            if int(lengths.max()) > self.limit:
                raise ValidationError(f"{self.backend} input exceeds {self.limit} tokens")
            total += int(lengths.sum())

        with ExitStack() as stack:
            for module in modules:
                stack.enter_context(module.register_forward_pre_hook(count, with_kwargs=True))
            yield lambda: total
            if not total:
                raise BackendError(f"{self.backend} returned no token usage")


class MetaEncoderBackend(_MultimodalBackend):
    """Keep the checkpoint's prompt renderer and JevEmbed's vector cache and scoring."""

    backend = "meta_encoder"
    repo = "facebook/meta-encoder-v1"
    revision = "7615b21aee6eee8838a4682a6346613f088257a1"
    dimension, context = 6656, 16384
    input_capabilities = image_capabilities()
    files = ["*.json", "*.jinja", "*.safetensors", "modeling_metaencoder.py"]

    @staticmethod
    def compile_request(request, prompts):
        _validate_questions(request)
        plans = compile_candidate_request(request, prompts)
        # Only the query cache key depends on state and images. The native renderer
        # also needs the entire question to determine each candidate's instruction.
        payload = serialize_for_mode({"state": request["state"], "images": request.get("images", [])},
                                     "compact_json_ordered")
        for plan in plans:
            q = request["questions"][plan.question_id]
            if plan.kind == "choice" and len(plan.labels) > 26:
                raise ValidationError("Meta Encoder supports at most 26 choices")
            if plan.kind == "score":
                levels = [str(value).strip() for value in q["criteria"]]
                if not all(levels) or len(set(levels)) != len(levels):
                    raise ValidationError("Meta Encoder requires distinct nonempty Score levels")
            spec = serialize_for_mode(q, "compact_json_ordered")
            indices = range(len(plan.labels))
            if plan.kind == "noul":
                # Native No, Yes order must become true, false for score_plan.
                plan.labels, indices = ["true", "false"], (1, 0)
            plan.inputs = [EmbeddingInput("query", spec, payload)]
            plan.inputs.extend(EmbeddingInput("document", spec, str(index)) for index in indices)
        return plans

    def _load_checkpoint(self, root, device, dtype):
        if not (root / "embedding_head.safetensors").is_file():
            raise BackendError("Meta Encoder snapshot lacks embedding_head.safetensors")
        self._native = load_snapshot_module(root / "modeling_metaencoder.py")
        placement = "auto" if self.config.device == "auto" else device
        model = self._native.MetaEncoder.from_pretrained(str(root), device_map=placement, dtype=dtype)
        if model.embedding_dim != self.dimension:
            raise BackendError("Unexpected Meta Encoder projection dimension")
        return model

    def encode(self, items):
        with self._lock, ExitStack() as stack:
            self.prepare()
            rows, states, questions = [], {}, {}
            for item in items:
                if item.instruction not in questions:
                    questions[item.instruction] = self._native.parse_question("task", json.loads(item.instruction))
                q = questions[item.instruction]
                text, instruction, images = "", "", []
                if item.role == "query":
                    if item.text not in states:
                        data = json.loads(item.text)
                        images = stack.enter_context(open_image_attachments(data["images"]))
                        states[item.text] = (*self._native.render_state(data["state"]), images)
                    text, instruction, images = states[item.text]
                query, options = self._native.decision_prompts(text, q.instructions, q.options,
                                                               q.descriptions, instruction)
                rows.append({**query, "images": images} if item.role == "query" else options[int(item.text)])
            with self._count_tokens(self._model.model) as usage:
                vectors = self._model.encode(rows, batch_size=self.config.batch_size)
                return EmbeddingBatch(vectors.tolist(), usage())


class _GemmaBackend(_MultimodalBackend):
    dimension, context = 768, 2048
    probability_precision = 0.0
    input_capabilities = image_capabilities(max_images=1)

    @classmethod
    def compile_request(cls, request, prompts):
        _validate_questions(request)
        return compile_native_request(request, prompts, path=f"native_{cls.backend}",
                                      native_state=True, noul_labels=("false", "true"))

    def _base_snapshot(self, *, weights=False):
        cfg = replace(self.config, model_name_or_path="google/embeddinggemma-2",
                      revision="f9972ac22e696a105c482202646979e33e4b5a1e")
        files = ["*.json", "*.model", "*.jinja"]
        return resolve_snapshot(cfg, allow_patterns=files + (["model.safetensors"] if weights else []))

    def evaluate(self, request, plans):
        if len(request.get("images", [])) > 1:
            raise ValidationError(f"{self.backend} supports at most one image")
        with self._lock:
            self.prepare()
            try:
                with open_image_attachments(request.get("images", [])) as images:
                    image = images[0] if images else None
                    with self._count_tokens(*self._encoders(image)) as usage:
                        predictions = self._predict(request, plans, image)
                        for plan in plans:
                            probs = predictions[plan.question_id]
                            if isinstance(probs, dict):
                                if set(probs) != set(plan.labels):
                                    raise BackendError("Unexpected decision labels")
                                probs = probs.values()
                            if any(type(p) not in (int, float) for p in probs):
                                raise BackendError("Non-numeric decision probability")
                        tolerance = max(1e-3, max(len(p.labels) for p in plans) * self.probability_precision)
                        return decision_response(self.config, plans, predictions, usage(), tolerance=tolerance)
            except (ValidationError, BackendError):
                raise
            except Exception as exc:
                raise BackendError(f"{self.backend} inference failed: {exc}") from exc


class GemmaRouterBackend(_GemmaBackend):
    backend = "gemma_router"
    probability_precision = 0.00005  # Native probabilities are rounded to four places.
    repo = "Ajeet-001/embeddinggemma2-decision-router"
    revision = "9809b3bc520b57f29e1c2e2df74f794708796337"
    files = ["*.json", "*gemmarouter.py", "model.safetensors"]

    def _load_checkpoint(self, root, device, dtype):
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        model = AutoModel.from_pretrained(str(root), trust_remote_code=True, local_files_only=True, dtype=dtype)
        return model.to(device).eval()

    def _tokenize(self, texts, **kwargs):
        # Upstream otherwise silently truncates state and option embeddings.
        kwargs.pop("max_length", None)
        kwargs["truncation"] = False
        return self._tokenizer(texts, **kwargs)

    def _encoders(self, image):
        yield self._model.encoder
        if image is not None:
            if getattr(self._model, "_mm_backbone", None) is None:
                self._model.config.backbone_model_id = str(self._base_snapshot(weights=True))
            yield self._model.get_multimodal_backbone()[1]

    def _predict(self, request, plans, image):
        state = request["state"]
        # Keep ordinary JSON fields called "image"/"audio" out of media extraction.
        if not isinstance(state, str):
            state = serialize_for_mode(state, "compact_json_ordered")
        elif not state.strip() or state.lstrip().startswith(("{", "[")):
            state = {"text": state} if state.strip() else {}
        questions = {}
        for qid, q in request["questions"].items():
            question = {**q, "instructions": serialize(q["instructions"])}
            if q["type"] == "choice":
                question["criteria"] = {k: k if v in (None, "") else serialize(v) for k, v in q["criteria"].items()}
            questions[qid] = question
        answers = self._model.decide(state, questions, images=image, tokenizer=self._tokenize, include_question=True)
        if set(answers) != set(questions) or any(answers[p.question_id].kind != p.kind for p in plans):
            raise BackendError("Router returned mismatched questions")
        return {key: answer.probabilities for key, answer in answers.items()}


class GemmaIndicBackend(_GemmaBackend):
    backend = "gemma_indic"
    repo = "sulabhkatiyar/embedding-gemma-multimodal-jev-indic"
    revision = "1af86451d9d602aaccedb31ddeed1a838dd4ca3b"
    files = ["code/egjev/*.py", "eg2_config/config.json", "egjev_config.json", "model.safetensors"]

    def _load_checkpoint(self, root, device, dtype):
        import torch
        from transformers import AutoProcessor

        package = load_snapshot_module(root / "code/egjev/__init__.py").__name__
        self._renderer = importlib.import_module(package + ".serialise")
        base = self._base_snapshot()
        tokenizer = importlib.import_module(package + ".tokenizer").load_tokenizer(str(base / "tokenizer.json"))
        native = importlib.import_module(package + ".model_eg2")
        model = self._load_indic(native, root).to(device)
        predictor = importlib.import_module(package + ".infer").Predictor(
            model, tok=tokenizer, max_len=self.limit, precision="bf16" if dtype == torch.bfloat16 else "fp32")
        predictor.images._proc = AutoProcessor.from_pretrained(str(base), local_files_only=True).image_processor
        return predictor

    @staticmethod
    def _load_indic(native, root):
        if sys.platform != "win32":
            return native.load_model(root)
        # On Windows the upstream mmap loader can crash on the 3 GB checkpoint.
        # Read directly into the final parameter storage without a second copy.
        from accelerate import init_empty_weights
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel

        cfg = AutoConfig.from_pretrained(str(root / "eg2_config"), local_files_only=True)
        mode = json.loads((root / "egjev_config.json").read_text())["option_mode"]
        with init_empty_weights():
            backbone = AutoModel.from_config(cfg, attn_implementation=native.attn_arg("sdpa", cfg))
            model = native.EGJev(backbone, mode)
        weights = load_file(root / "model.safetensors", backend="pread")
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval()

    def _encoders(self, image):
        return (self._model.model,)

    def _question(self, q):
        kind, criteria = q["type"], q.get("criteria")
        row = {"type": kind, "instructions": serialize(q["instructions"])}
        if kind == "choice":
            row["options"] = [{"label": k, "description": v} for k, v in criteria.items()]
        elif kind == "score":
            row["options"] = [self._renderer.render_level(level) for level in criteria]
        else:
            row["instructions"] = self._renderer.render_noul_criteria(row["instructions"], criteria)
        return row

    def _predict(self, request, plans, image):
        try:
            questions = [self._question(request["questions"][p.question_id]) for p in plans]
            answers = self._model.predict(request["state"], questions, image=image)
        except ValueError as exc:
            raise ValidationError(f"Invalid Indic input: {exc}") from exc
        predictions = {}
        for plan, answer in zip(plans, answers, strict=True):
            if answer["dropped"]:
                raise ValidationError(f"{plan.question_id} exceeds the {self.limit}-token Indic context")
            if answer["type"] != plan.kind:
                raise BackendError("Indic returned a mismatched question type")
            probs = answer["probs"]
            if plan.kind == "noul":
                (positive,) = probs
                probs = [1 - positive, positive]
            predictions[plan.question_id] = probs
        return predictions
