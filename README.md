# marvin-ai-ollama

[Ollama](https://ollama.com) for [Marvin](https://github.com/InnerOpen/marvin), as an AI provider plugin:
models you host yourself.

- chat, **tool calls** (whether a call yields tools depends on the loaded model: llama3.1+, qwen2.5…),
  **structured output** (Ollama's `format`) and **embeddings** (`/api/embeddings`, default model
  `nomic-embed-text`)
- **model pulls**: Marvin can download a model into your Ollama on demand (`/api/pull`)
- **self-hosted**: runs cost $0, so there is no price table
- plain HTTP through `httpx`; no vendor SDK. Images are not sent (`supports_vision` is false).

## Install

This plugin is baked into the Marvin backend image (the `plugins` group in Marvin's `pyproject.toml`, pinned
to a release tag), so there is nothing to install. Only a platform admin changes what the image holds; every
workspace can then pick the provider in **Settings → AI**. To change the version, move the pin in Marvin.
An entry in the chart's `plugins.packages` for a package the image already has is dropped in favour of the
image's copy.

It registers in the `marvin.ai_providers` entry-point group under the slug `ollama`. Marvin core ships no AI
provider of its own. **Admin → Plugins** lists `marvin-ai-ollama` with kind *AI provider*.

## Settings

| Setting | |
|---|---|
| `OLLAMA_BASE_URL` | Ollama's REST endpoint; default `http://localhost:11434`. A trailing `/api` is tolerated. |

No key is needed. A workspace can set its own base URL on its provider row.

## Develop

```sh
uv run --extra dev pytest -q
uv run --extra dev ruff check . && uv run --extra dev ruff format --check .
```

The tests never call a real Ollama. `tests/fake_server.py` is a fake Ollama server behind
`httpx.MockTransport` (the provider takes an optional `http_client`); the SDK's conformance kit
(`marvin_integration_sdk.ai.testing`) runs over it. `tests/test_live.py` is a smoke test against a
real server, skipped unless `OLLAMA_BASE_URL` is set (`OLLAMA_MODEL` picks the model).
