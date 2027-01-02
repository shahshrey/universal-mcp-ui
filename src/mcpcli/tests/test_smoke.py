import json
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[3]

MCP_SERVER = """
import json
import sys

RESULTS = {
    "initialize": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "serverInfo": {"name": "smoke", "version": "1.0.0"},
    },
    "ping": {},
    "tools/list": {"tools": [{"name": "smoke-tool", "description": "A test tool"}]},
}

for line in sys.stdin:
    request = json.loads(line)
    if request.get("id") is not None:
        response = {"jsonrpc": "2.0", "id": request["id"], "result": RESULTS[request["method"]]}
        print(json.dumps(response), flush=True)
"""


@pytest.fixture
def config_file(tmp_path):
    server = tmp_path / "server.py"
    server.write_text(MCP_SERVER)
    config = tmp_path / "server_config.json"
    config.write_text(
        json.dumps({"mcpServers": {"smoke": {"command": sys.executable, "args": [str(server)]}}})
    )
    return config


@pytest.mark.parametrize(
    ("command", "expected"),
    [("ping", "Server is up and running"), ("list-tools", "smoke-tool")],
)
def test_cli_talks_to_a_stdio_server(config_file, command, expected):
    result = subprocess.run(
        [sys.executable, "-m", "mcpcli", "--config-file", str(config_file), "--server", "smoke", command],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )

    assert expected in result.stdout, result.stdout + result.stderr


def test_streamlit_app_loads_the_configured_server(config_file):
    app = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=60).run()

    app.sidebar.text_input[0].set_value(str(config_file)).run()

    assert not app.exception
    assert not app.error
    assert app.sidebar.selectbox[0].options == ["smoke"]
