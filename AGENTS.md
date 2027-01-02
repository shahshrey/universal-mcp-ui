# universal-mcp-ui

Python client for Model Context Protocol servers over stdio: a CLI (`mcp-cli`) and a Streamlit UI, with chat through OpenAI, Anthropic or Ollama.

## Layout

- `src/mcpcli/__main__.py`: CLI. `chat_handler.py` and `llm_client.py` handle chat.
- `src/mcpcli/transport/stdio/stdio_client.py`: starts the server process and carries the messages.
- `src/mcpcli/messages/`: one sender per protocol message, with models in `message_types/`.
- `streamlit_app.py`: the web UI.
- `src/mcpcli/tests/`: unit tests, plus `test_smoke.py`, which runs the CLI against a small stdio server and loads the UI.

## Commands

uv and `uv.lock`, on Python 3.12 (`.python-version`). `pdm.lock` pins different versions and is not used by these commands. Keep `--frozen`: without it, current uv rewrites `uv.lock`.

- Install: `uv sync --frozen --all-extras`
- Test: `uv run --frozen pytest`
- CLI: `uv run --frozen mcp-cli --server <name> ping`
- UI: `uv run --frozen streamlit run streamlit_app.py`
- Build: `uv build`
- There is no typecheck or enforced lint. `uvx ruff check .` reports over 200 existing errors.

## Credentials

Tests need none. Chat needs `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, or a running Ollama. Servers are listed in `server_config.json`, which is gitignored because it can hold secrets; create it with a top-level `mcpServers` object.

## Deploy

A merge to `main` deploys nothing. This repository is public, so never commit a server config, key or private path.

## Traps

- The CLI exits 1 after a successful command: its cleanup calls `__aexit__()` without arguments. Check the output, not the exit code.
- In the UI, chat, List Tools, List Resources and Ping never finish, because `stdio_client` never finishes closing when used with `async with`.
- `README.md` lists older defaults and omits Anthropic; `uv run --frozen mcp-cli --help` is current.
