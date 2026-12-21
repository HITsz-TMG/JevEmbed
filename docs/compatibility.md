# Compatibility boundaries

JevEmbed v0.1 implements Jev-shaped JSON contracts based on the [API documentation](https://docs.typesafe.ai/api) and [Noul documentation](https://docs.typesafe.ai/primitives/noul). Noul criteria must be omitted or provide a complete true/false pair; empty, partial, and null criteria return HTTP 422. JevEmbed does not claim drop-in compatibility with the full official SDK or service.

| Area | JevEmbed v0.1 behavior |
| --- | --- |
| Input | State and instructions accept strings, objects, or arrays; nested JSON accepts finite numbers, booleans, and null |
| Multimodal input | Kanana, Multimodal Gemma joint, and Meta Encoder accept multiple inline PNG/JPEG/WebP `images`. Decision Router and EG-JEV Indic accept one. Kanana also accepts explicit `state_format: messages`. Remote decision models publish their capabilities; other backends reject images; see [request format](http.md#image-and-message-requests-kanana) |
| Top-level output | Only `model`, `answers`, and `usage`; diagnostics use a separate interface |
| Choice | One or more candidates, with no fixed count limit; null descriptions encode the name alone; ties follow request order. Large candidate sets increase inference work and memory use |
| Score | 2–10 levels; level numbers are excluded from encoded text; full distribution with string numeric keys |
| Structured Score legend | Original objects and arrays are retained; the official output table describes `map<string,string>`, so SDK consumers should treat this as a compatibility difference |
| Noul | Only `type` and `noul`; the default embedding configurations use retrieval queries, while CLM compares state/question text with true/false candidates |
| Model selection | Explicit registration and aliases; canonical response ID; no silent fallback |
| HTTP model field | Required; Python calls may use the default model |
| HTTP resource limits | Configurable body, question, embedding-input, and active-request caps; 413 for size/work violations and 429 when busy; Python calls are unaffected |
| Validation | Unknown fields, empty questions, invalid JSON, NaN/Infinity, and ambiguous criteria return 422 |
| Backend failures | HTTP 502; the entire request fails without partial answers |
| Confidence | Normalized entropy by default; CLM uses the top-probability margin; neither is prediction accuracy |
| Usage | Tokens actually encoded on this call; cache hits are excluded; `output_tokens=0`; not official billing usage |
| `GET /v1/models` | Registered IDs, aliases, declared `input_capabilities`, and `input_capabilities_status`; remote capability discovery may be `unavailable` while the model service is offline |
| HTTP embedding backend | Float vectors, index reordering, batching, per-call usage, and bounded retries; requires a compatible `/v1/embeddings` service |
| HTTP length enforcement | The deployment must reject overlong inputs; the generic adapter rejects truncation and server-owned templates |
| Local templates | Sentence Transformers models use repository modules with `include_prompt=true`; the paired-projection backend supports configurable text rendering and pooling |
| Revisions | Published traces record resolved revisions when available and file hashes; unknown upstream commits remain explicitly unknown |
| E5 | XLM-R, 1024-dimensional mean pooling; Instruct/Query queries and unprefixed documents; no remote code; 512-token limit |

The supported model configurations are listed in the [README](../README.md#model-list). NV-Embed-v2 is not supported.

## Model configuration and loading

Configurations are stored in `configs/<model-id>.yaml`. Repository IDs work as aliases, while responses use the canonical short ID. Unknown IDs, including `jev-latest`, are rejected.

The JevEmbed releases are fine-tuned for Choice, Score, and Noul and use 1,024-token truncation.

KaLM-embedding-multilingual-mini-instruct-v2.5 requires `trust_remote_code: true`. Qwen3-Embedding-0.6B, Qwen3-Embedding-4B, Qwen3-Embedding-8B, multilingual-e5-large-instruct, and CLM-v0.1-8B use `false`. Loading failures do not change trust or pooling settings. Pin revisions and dependency versions to reproduce results.

CLM-v0.1-8B uses separate state/action projections and [model-specific prompts](../configs/clm-v0.1-8b.yaml), with Choice/Score temperature 0.01 and Noul slope 100. See the [CLM-v0.1-8B guide](clm.md).

## Dependencies

| Dependency | Purpose |
| --- | --- |
| PyYAML | Load YAML model configurations |
| NumPy | Handle embedding arrays |
| PyTorch | Run CPU or CUDA inference |
| Transformers | Load models and tokenizers |
| sentence-transformers | Use repository-provided modules, encoding, and pooling |
| httpx | Call a compatible `/v1/embeddings` service |
| FastAPI | Expose the Jev-shaped HTTP API |
| Uvicorn | Run the HTTP server |

The tested stack uses PyTorch 2.8.0, Transformers 4.51.0, sentence-transformers 5.3.0, NumPy 1.26.4, and PyYAML 6.0.3. Transformers 4.51.0 is pinned for KaLM-embedding-multilingual-mini-instruct-v2.5 compatibility. Choose a PyTorch wheel for your hardware; CPU inference needs no FlashAttention.

Optional [LoRA training](training.md) supports the Sentence Transformers models on one or more GPUs; CLM's paired-projection backend is inference-only. Automatic prompt optimization and scalar calibration fitting are not implemented. The [JevEmbed-Data test results](../reports/JEVEMBED_DATA_TEST.md) compare the six base models and three fine-tuned models. Separate [KaLM](../reports/OPEN_JEV_KALM_LORA.md) and [Qwen3 0.6B](../reports/OPEN_JEV_QWEN3_0.6B_LORA.md) reports compare base and LoRA models on Open-Jev validation.

## Decision model runtimes

The new decision models have incompatible Transformers requirements. Install each group in a separate environment; do not combine these extras.

| Extra | Models | Runtime |
| --- | --- | --- |
| `clm,jeva` | CLM-Qwen3.5-2B and Jeva-4B | Python 3.12, Torch 2.9.1, Transformers 5.17.0 |
| `gemma-decision` | mrm8488 and qnaug EmbeddingGemma decision heads | Torch 2.10 or later, Transformers 5.19.0; BF16 or FP32 |
| `multimodal-embeddings` | Meta Encoder v1, EmbeddingGemma 2 Decision Router, EG-JEV Indic | Torch 2.9+, Transformers 5.20.2, FP32 or CUDA BF16 |
| `kanana` | Kanana-2-v-decide-3b-2611 | Torch 2.10.0, Transformers 5.5.3 |
| `gemma-multimodal` | Danny-Dasilva EmbeddingGemma 2 multimodal joint member | Torch 2.11.0, Torchvision 0.26.0, Transformers 5.19.0; CPU FP32 or CUDA BF16 |
| `local` with tested constraints | Existing Sentence Transformers embedding configurations | Torch 2.8.0, Transformers 4.51.0, Sentence Transformers 5.3.0 |

Install each group with `python -m pip install -e '.[clm,jeva,server]'`, `python -m pip install -e '.[gemma-decision,server]'`, or `python -m pip install -e '.[kanana,server]'`. Jeva is pinned to commit `e2104e0720100f979f2cdd456a1cbbee96da0abd`. The existing `local` extra uses a different Transformers version.

Use BF16 or FP32 for EmbeddingGemma; FP16 can produce NaNs. The mrm8488 model does not support custom Noul criteria. Model configurations pin their checkpoints and document the selected backend. `--explain` checks request compilation but does not verify model loading or full-checkpoint inference.

### Multimodal embedding models

Install the three adapters in one environment. For example, to compare the two single-image models in Playground, run

```bash
python -m pip install -e '.[multimodal-embeddings,server]'
python -m jevembed --playground \
  --config configs/embeddinggemma2-decision-router.yaml \
  --config configs/embedding-gemma-multimodal-jev-indic.yaml
```

Open [Playground](http://127.0.0.1:8000/playground/) and select Compare. Loaded models stay in memory, so allow enough RAM or VRAM for both checkpoints and the Router vision backbone. To use Meta Encoder, pass `--config configs/meta-encoder-v1.yaml`. Its full weights require roughly 57 GB of storage. All three support Choice, Score, and Noul. Use at least two distinct Choice labels and nonempty instructions.

| Checkpoint | Images per request | Context | How decisions are made |
| --- | ---: | ---: | --- |
| [Meta Encoder v1](https://huggingface.co/facebook/meta-encoder-v1) | 0–10 | 16,384 tokens per input | The native renderer produces separate query and candidate embeddings. JevEmbed caches them and scores cosine similarities at temperature 0.02. Use 2–26 choices and distinct nonempty Score levels. |
| [EmbeddingGemma 2 Decision Router](https://huggingface.co/Ajeet-001/embeddinggemma2-decision-router) | 0–1 | 2,048 tokens per input | The native router combines embedding similarity with a learned head. Text-only Choice uses the head alone. Its image path is experimental. |
| [EG-JEV Indic](https://huggingface.co/sulabhkatiyar/embedding-gemma-multimodal-jev-indic) | 0–1 | 2,048 tokens per packed sequence | The native encoder uses typed decision heads. Supply a nonempty state. The adapter rejects a request if any question cannot fit. Review the model card's research and noncommercial terms before use. |

Image tokens count toward the context limits. The adapters reject overflow and extra images. For offline use, cache the pinned snapshots before setting `local_files_only: true`. Both Gemma adapters also use [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) at revision `f9972ac22e696a105c482202646979e33e4b5a1e`. Indic uses its processor and tokenizer. Router loads its visual backbone on the first image request. The configurations enable checkpoint code, so use trusted snapshots only.
