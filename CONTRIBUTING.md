# Contributing to JevEmbed

Thank you for helping improve JevEmbed.

## Development and validation

Install the development dependencies and run the test suite from the repository root:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use fixtures and mock models without downloading model weights. Save generated traces under the ignored `artifacts/` directory.

## Adding multimodal model adapters

Reuse the [shared runtime and adapter contracts](docs/design.md#shared-runtime-and-model-adapters) before adding model-specific code:

- Declare image support with `image_capabilities()` and use the common request, message, and capability validation in `media.py`. Decode attachments with `open_image_attachments()` when a native processor needs Pillow images; pass validated data URIs through unchanged when the native processor decodes them itself.
- Reuse `compile_candidate_request()` or `compile_native_request()` for task metadata and candidate plans. Keep the model's renderer, vision preprocessing, context policy, and native inference in its adapter.
- Reuse `LocalModelBackend`, `resolve_snapshot()`, and device/dtype helpers for local model loading. Use `decision_response()` for native probability validation and standard responses; embedding backends retain the client's shared cache and scoring path.
- Add built-in factory/compiler/diagnostic metadata to `backends/registry.py` and the accepted backend name in `ModelConfig`. Do not add model-name dispatch branches in `client.py` or duplicate the common upload component.
- Cover text compatibility, multiple image order, capability rejection before loading, native result mapping, and cleanup on errors with tests that need no downloaded weights. Document full-checkpoint GPU validation separately from these tests.

Build the wheel and source distribution before publishing a release:

```bash
python -m build
```
