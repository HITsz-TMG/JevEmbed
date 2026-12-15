"""Expose a JevEmbed decision server in a local registry with separate runtimes."""

import threading
from types import SimpleNamespace

from ..compiler import compile_native_request
from ..errors import BackendError, ValidationError
from ..scoring import decision_response

_CAPABILITY_DISCOVERY_TIMEOUT = 2.0


def compile_http_decision_request(request, prompts):
    return compile_native_request(request, prompts, path="remote_native_decision",
                                  native_state=True, noul_labels=("false", "true"))


class HTTPDecisionBackend:
    def __init__(self, *, config):
        self.config = config
        self._capabilities = None
        self.input_capabilities_status = "unavailable"
        self._lock = threading.RLock()
        self.metadata = {"base_url": config.base_url, "remote_model": config.model_name_or_path}

    def _call(self, method, path, *, timeout=None, **kwargs):
        try:
            import httpx
        except ImportError as exc:
            raise BackendError("Install jevembed[http] for remote decision models") from exc
        headers = {}
        if self.config.api_key_env:
            import os
            key = os.environ.get(self.config.api_key_env)
            if not key:
                raise BackendError(f"Missing API key environment variable: {self.config.api_key_env}")
            headers["Authorization"] = "Bearer " + key
        try:
            with httpx.Client(timeout=self.config.timeout if timeout is None else timeout) as client:
                response = client.request(method, self.config.base_url.rstrip("/") + path,
                                          headers=headers, **kwargs)
            if 400 <= response.status_code < 500:
                detail = response.json().get("detail", "Remote decision request rejected")
                raise ValidationError(f"Remote decision HTTP {response.status_code}: {detail}")
            response.raise_for_status()
            return response.json()
        except (ValidationError, BackendError):
            raise
        except Exception as exc:
            raise BackendError(f"Remote decision service failed: {type(exc).__name__}") from exc

    @property
    def input_capabilities(self):
        with self._lock:
            if self._capabilities is None:
                try:
                    models = self._call("GET", "/models", timeout=min(
                        self.config.timeout, _CAPABILITY_DISCOVERY_TIMEOUT)).get("data", [])
                    model = next((m for m in models if m.get("id") == self.config.model_name_or_path
                                  or self.config.model_name_or_path in m.get("aliases", [])), None)
                    if model is None:
                        raise BackendError("Configured decision model is absent from the remote model registry")
                    self._capabilities = dict(model.get("input_capabilities", {}))
                    self.input_capabilities_status = "available"
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    raise BackendError("Remote decision returned invalid input capabilities") from exc
            return self._capabilities

    def prepare(self):
        self.input_capabilities
        return self.metadata

    def evaluate(self, request, plans):
        body = self._call("POST", "/systemone", json={**request, "model": self.config.model_name_or_path})
        try:
            predictions = {}
            for plan in plans:
                answer = body["answers"][plan.question_id]
                if answer["type"] != plan.kind:
                    raise BackendError("Remote decision returned a different question type")
                probabilities = ({"false": 1 - answer["noul"], "true": answer["noul"]}
                                 if plan.kind == "noul" else answer["probabilities"])
                predictions[plan.question_id] = SimpleNamespace(
                    probabilities=probabilities, expected_level=answer.get("score") if plan.kind == "score" else None)
            response, diagnostics = decision_response(
                self.config, plans, predictions, body["usage"]["input_tokens"])
            if set(body["answers"]) != {p.question_id for p in plans} or body["usage"].get("output_tokens") != 0:
                raise BackendError("Remote decision returned an invalid response schema")
            # Rebuild the answer from validated probabilities. In particular,
            # never trust an upstream choice label that contradicts its scores.
            return response, diagnostics
        except (KeyError, TypeError, ValueError) as exc:
            raise BackendError("Remote decision returned an invalid response") from exc
