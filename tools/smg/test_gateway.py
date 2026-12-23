# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Run ts serve, the installed SMG and a CPU-only scripted ZMQ engine."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

WORDS = [
    "[UNK]",
    "<think>",
    "</think>",
    "plan",
    "left",
    "right",
    "</",
    "think>",
    "literal",
    "repeat",
    "normal",
]


def _engine():
    from test.cli._fixtures.fake_engine import serve

    def tokens(request):
        if WORDS.index("literal") in request.input_ids:
            return [3, 2, 4, 6, 7, 5]
        if WORDS.index("repeat") in request.input_ids:
            return [3, 2, 4, 2, 5]
        return [3, 2, 4, 5]

    serve(respond=tokens)


def _snapshot(directory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tok = Tokenizer(
        models.WordLevel({s: i for i, s in enumerate(WORDS)}, unk_token="[UNK]")
    )
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.decoder = decoders.Fuse()
    tok.add_tokens(["<think>", "</think>"])
    tok.save(str(directory / "tokenizer.json"))
    template = "{{ messages[-1].content }} <think>"
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {"chat_template": template, "tokenizer_class": "PreTrainedTokenizerFast"}
        )
    )
    (directory / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": len(WORDS),
            }
        )
    )


@pytest.fixture(scope="module")
def gateway(tmp_path_factory):
    from test.cli.test_serve_smg_integration import _free_port, _wait_http_200

    folder = tmp_path_factory.mktemp("qwen3")
    _snapshot(folder)
    root = Path(__file__).resolve().parents[2]
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        TS_SERVE_ENGINE_MODULE="tools.smg.test_gateway",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    with (folder / "server.log").open("w+") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tokenspeed.cli",
                "serve",
                "--model",
                str(folder),
                "--served-model-name",
                "test-qwen3",
                "--reasoning-parser",
                "qwen3_thinking",
                "--tool-call-parser",
                "qwen_xml",
                "--node-rank",
                "0",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--prometheus-host",
                "127.0.0.1",
                "--prometheus-port",
                str(_free_port()),
                "--worker-startup-check-interval",
                "1",
                "--engine-startup-timeout",
                "45",
                "--gateway-startup-timeout",
                "45",
                "--drain-timeout",
                "3",
            ],
            env=env,
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 95
            while proc.poll() is None and time.monotonic() < deadline:
                if _wait_http_200(f"{url}/readiness", time.monotonic() + 1):
                    break
            else:
                log.seek(0)
                pytest.fail(log.read()[-4000:])
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("prompt", "expected", "count"),
    [
        ("normal", "leftright", 4),
        ("repeat", "leftright", 5),
        ("literal", "left</think>right", 6),
    ],
)
def test_closer_delivery(gateway, stream, prompt, expected, count):
    body = {
        "model": "test-qwen3",
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        f"{gateway}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=30) as response:
        if stream:
            parts = [p[5:].strip() for p in response if p.startswith(b"data:")]
            assert parts[-1] == b"[DONE]"
            packets = [json.loads(x) for x in parts[:-1]]
        else:
            packets = [json.load(response)]
    choices = [c for p in packets for c in p["choices"]]
    fields = [c["delta" if stream else "message"] for c in choices]
    assert "".join(z.get("reasoning_content") or "" for z in fields) == "plan"
    assert "".join(z.get("content") or "" for z in fields) == expected
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["stop"]
    usage = next(p["usage"] for p in reversed(packets) if p.get("usage"))
    assert usage["completion_tokens"] == count


if __name__ == "__main__":
    _engine()
