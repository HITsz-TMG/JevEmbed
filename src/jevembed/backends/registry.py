"""Backend construction and request policies, independent of client orchestration.

No model dependencies are imported by factories until prepare()/encode().
"""

from dataclasses import dataclass, field
from typing import Callable

from ..compiler import compile_request
from ..errors import ValidationError
from .clm_qwen35 import compile_clm_request
from .embeddinggemma_decision import (
    ClefGemmaDecisionBackend, GemmaTypedDecisionBackend, compile_clef_request, compile_gemma_request,
)
from .gemma_multimodal import GemmaMultimodalBackend, compile_multimodal_gemma_request
from .http import HTTPEmbeddingBackend
from .http_decision import HTTPDecisionBackend, compile_http_decision_request
from .jeva_decide import JevaDecisionBackend, compile_jeva_request
from .kanana_decide import KananaDecideBackend, compile_kanana_request
from .paired_projection import PairedProjectionBackend
from .sentence_transformers import SentenceTransformersBackend
from .multimodal_embeddings import GemmaIndicBackend, GemmaRouterBackend, MetaEncoderBackend


@dataclass(frozen=True)
class BackendSpec:
    """Declare the parts of the common execution flow that an adapter replaces."""

    factory: Callable | None = None
    compiler: Callable | None = None
    native_decisions: bool = False
    prompt_diagnostics: dict = field(default_factory=dict)
    concurrent_encoding: bool = False

    def compile(self, request, config):
        compiler = self.compiler or compile_request
        if self.compiler is None and config.prompts.version == "clm-qwen35-chat-options-v1":
            compiler = compile_clm_request
        return compiler(request, config.prompts)

    def diagnostics(self, config):
        diagnostics = {}
        if config.prompts.version == "clm-qwen35-chat-options-v1":
            diagnostics.update(renderer="qwen3.5_chat_options", state_and_candidates_encoded_separately=True,
                               answer_position_pooling=True)
        diagnostics.update(self.prompt_diagnostics)
        if self.native_decisions:
            diagnostics.setdefault("vector_similarity_scoring", False)
        return diagnostics

    def owns_encoding_lock(self, backend):
        # Injected custom implementations keep whole-request serialization.
        return self.concurrent_encoding and isinstance(backend, self.factory)


BACKENDS = {
    "sentence_transformers": BackendSpec(SentenceTransformersBackend, concurrent_encoding=True),
    "http": BackendSpec(HTTPEmbeddingBackend, concurrent_encoding=True),
    "paired_projection": BackendSpec(PairedProjectionBackend, concurrent_encoding=True),
    "kanana_decide": BackendSpec(
        KananaDecideBackend, compile_kanana_request,
        prompt_diagnostics={"instruction_preserved": True, "renderer": "checkpoint_native",
                            "query_format": "state/question JSON payload; native chat template applied at inference"},
        concurrent_encoding=True),
    "jeva_decide": BackendSpec(
        JevaDecisionBackend, compile_jeva_request, native_decisions=True,
        prompt_diagnostics={"renderer": "native_jeva_decision_api"}),
    "gemma_typed_decision": BackendSpec(
        GemmaTypedDecisionBackend, compile_gemma_request, native_decisions=True,
        prompt_diagnostics={"renderer": "separate_state_question_option_pooling"}),
    "clef_gemma_decision": BackendSpec(
        ClefGemmaDecisionBackend, compile_clef_request, native_decisions=True,
        prompt_diagnostics={"renderer": "single_sequence_question_option_span_pooling"}),
    "gemma_multimodal": BackendSpec(
        GemmaMultimodalBackend, compile_multimodal_gemma_request, native_decisions=True,
        prompt_diagnostics={"renderer": "native_multimodal_joint_state_question_option_spans"}),
    "meta_encoder": BackendSpec(
        MetaEncoderBackend, MetaEncoderBackend.compile_request, concurrent_encoding=True,
        prompt_diagnostics={"renderer": "native_meta_encoder", "vector_similarity_scoring": True}),
    "gemma_router": BackendSpec(
        GemmaRouterBackend, GemmaRouterBackend.compile_request, native_decisions=True,
        prompt_diagnostics={"renderer": "native_gemma_router", "vector_similarity_scoring": True}),
    "gemma_indic": BackendSpec(
        GemmaIndicBackend, GemmaIndicBackend.compile_request, native_decisions=True,
        prompt_diagnostics={"renderer": "native_gemma_indic"}),
    "http_decision": BackendSpec(
        HTTPDecisionBackend, compile_http_decision_request, native_decisions=True,
        prompt_diagnostics={"renderer": "remote_native_decision_api"}),
}


def backend_spec(config, backend=None):
    if config.backend in BACKENDS:
        return BACKENDS[config.backend]
    if config.backend != "custom" or backend is None:
        raise ValidationError("custom backend must be supplied")
    # Custom backends can opt into native decisions without editing this table
    # or the client. The existing encode-only interface keeps its defaults.
    return BackendSpec(compiler=getattr(backend, "compile_request", None),
                       native_decisions=getattr(backend, "native_decisions", False),
                       prompt_diagnostics=dict(getattr(backend, "prompt_diagnostics", {})))
