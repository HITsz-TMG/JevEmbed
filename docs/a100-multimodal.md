# A100: run Kanana and Multimodal Gemma together

Run two services from the same source directory, each with its own Python environment. Gemma serves decisions on `127.0.0.1:8023`; the Kanana service hosts Playground and proxies Gemma on `127.0.0.1:8022`. Only forward port 8022 to your computer. These ports avoid the older demo on 8012/8013.

This guide uses the existing A100 account layout under `/mnt/data/zxp`. The source directory below is an example extraction location; adjust it if you put the files elsewhere. Run commands in idle remote bash terminals. Use separate terminals for the two servers and leave their processes running.

## Source and GPU

Extract the supplied source archive to a new directory, then enter it:

```bash
mkdir -p /mnt/data/zxp/jevembed-reuse-20261207
python3 -m zipfile -e ~/JevEmbed-multimodal-reuse-20261207.zip /mnt/data/zxp/jevembed-reuse-20261207
cd /mnt/data/zxp/jevembed-reuse-20261207/JevEmbed-multimodal-reuse-20261207
nvidia-smi
df -h /mnt/data /tmp
ss -ltnp 'sport = :8022 or sport = :8023'
```

The examples use GPU 1, as the previous Kanana validation did. Select a GPU with enough free memory before starting. Both services can use the same A100 if both models fit; if needed, use a different physical GPU for the Gemma service by changing its `CUDA_VISIBLE_DEVICES`. Inside each process the selected card is `cuda:0`. Registry responses do not load the weights; memory use increases on the first inference request.

## Prepare the two environments

Reuse the working Kanana environment:

```bash
/mnt/data/zxp/venvs/jevembed-kanana/bin/python -m pip install --no-cache-dir -e '.[http,server]'
/mnt/data/zxp/venvs/jevembed-kanana/bin/python -c 'import torch,transformers; print(torch.__version__, transformers.__version__); print("CUDA:", torch.cuda.is_available())'
```

Kanana's configured runtime is Torch 2.10.0 / Torchvision 0.25.0 / Transformers 5.5.3. If that environment is absent, create it with Python 3.12 and install `.[kanana,http,server]` there. Keep Gemma's newer dependencies in their own environment.

The previous Gemma environment setup was incomplete. Prepare a separate environment for this run:

```bash
python3 -m venv /mnt/data/zxp/venvs/jevembed-gemma2-reuse
/mnt/data/zxp/venvs/jevembed-gemma2-reuse/bin/python -m pip install --no-cache-dir \
  torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
/mnt/data/zxp/venvs/jevembed-gemma2-reuse/bin/python -m pip install --no-cache-dir -e '.[gemma-multimodal,server]'
/mnt/data/zxp/venvs/jevembed-gemma2-reuse/bin/python -m pip check
/mnt/data/zxp/venvs/jevembed-gemma2-reuse/bin/python -c 'import torch,transformers; from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model; print(torch.__version__, transformers.__version__); print("CUDA:", torch.cuda.is_available())'
```

These wheels use CUDA 12.8, matching the previous Kanana CUDA environment. Do not proceed past a failed installation or import check. Earlier preparation encountered insufficient disk space; `--no-cache-dir` avoids retaining an extra pip download cache, but the installed environment and model weights still need disk space.

## Cache Gemma weights and the image processor

In the Gemma terminal, reuse the prior cache location and finish any incomplete downloads:

```bash
export HF_HOME=/mnt/data/zxp/jevembed-mm-web-20261206/hf
export HF_HUB_DISABLE_XET=1
/mnt/data/zxp/venvs/jevembed-gemma2-reuse/bin/python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download(
    'Danny-Dasilva/embeddinggemma-2-multimodal-typed-decision',
    revision='f9074d686e0a324dd4832911c891af1cca654300',
    allow_patterns=['config.json', 'gemma_decision/*.py', 'joint/config.json',
                    'joint/head.safetensors', 'joint/backbone/*'], max_workers=2))
print(snapshot_download(
    'google/embeddinggemma-2', revision='914f7f89142e33e77833254d9c9b90c3cef7303b',
    allow_patterns=['*.json', '*.jinja', 'tokenizer.model'], max_workers=2))
PY
```

Use your working Hugging Face endpoint or mirror for these downloads. If the checkpoint or base repository requires access approval, complete that with your own account before retrying. Set `HF_HUB_OFFLINE=1` only after both downloads finish successfully.

## Terminal 1: start Gemma

From the new source directory:

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=1
export NO_PROXY=127.0.0.1,localhost,::1
export HF_HOME=/mnt/data/zxp/jevembed-mm-web-20261206/hf
export HF_HUB_OFFLINE=1
/mnt/data/zxp/venvs/jevembed-gemma2-reuse/bin/python -m jevembed \
  --config configs/embeddinggemma-2-multimodal-joint.yaml \
  --host 127.0.0.1 --port 8023 --serve
```

Keep this terminal running. The explicit `--serve` flag starts the HTTP server rather than waiting for a CLI input request.

## Terminal 2: start Kanana and the shared webpage

Enter the same new source directory in a second idle remote terminal. Create a local proxy configuration pointing to Gemma's new port:

```bash
cd /mnt/data/zxp/jevembed-reuse-20261207/JevEmbed-multimodal-reuse-20261207
mkdir -p configs/local
/mnt/data/zxp/venvs/jevembed-kanana/bin/python - <<'PY'
from pathlib import Path
import yaml
config = yaml.safe_load(Path('configs/embeddinggemma-2-multimodal-remote.yaml').read_text())
config['base_url'] = 'http://127.0.0.1:8023/v1'
Path('configs/local/gemma-remote-8023.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
PY
curl --noproxy '*' -fsS http://127.0.0.1:8023/v1/models
```

Reuse Kanana's previous local-weight configuration, then start the webpage:

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=1
export NO_PROXY=127.0.0.1,localhost,::1
export HF_HUB_OFFLINE=1
/mnt/data/zxp/venvs/jevembed-kanana/bin/python -m jevembed \
  --config /mnt/data/zxp/jevembed-mm-web-20261206/kanana-a100.yaml \
  --config configs/local/gemma-remote-8023.yaml \
  --host 127.0.0.1 --port 8022 --playground
```

If the web directory's Kanana YAML is absent, the earlier validated configuration is `/mnt/data/zxp/jevembed-mm-validation-20261206/kanana-a100.yaml`. Confirm that its `model_name_or_path` still exists. Both YAMLs are local runtime files; the source archive does not contain your server's weights or local configuration.

## Open the webpage and validate

On Windows, use the existing SSH host alias from a separate PowerShell:

```powershell
ssh -N -L 8022:127.0.0.1:8022 zxp_hitsz
```

Alternatively, forward remote port 8022 through VS Code's Ports panel. Open <http://127.0.0.1:8022/playground/#/compare>. The two registered models should be `kanana-2-v-decide-3b-2611` and `embeddinggemma-2-multimodal-joint`. If the models do not appear, inspect the remote services first:

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8023/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:8022/v1/models
```

Choose both models, attach two small images, and try Choice with at least two options. Test Score and Noul as separate requests. Start with English instructions because that is within the models' published language coverage. Both services stay online; Compare sends the same image input to each model sequentially. The first request can take longer while weights load.

The default HTTP body limit is 2 MiB including base64, images, and text. A 413 response means the request is too large; reduce the image sizes. A 422 response reports input validation or context limits. A 502 response needs the corresponding service's terminal traceback. A successful `/v1/models` request only verifies service registration; actual image inference must return results from both models to complete the GPU validation.

Kanana's full checkpoint has a previous A100 validation record. Gemma's full-checkpoint A100 inference remains to be verified with this setup.
