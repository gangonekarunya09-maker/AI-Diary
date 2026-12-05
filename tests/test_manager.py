import sys
import time
from pathlib import Path

from app.llm.manager import LlamaServerManager, _detect_gpu

FAKE_SERVER = r'''
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--model", required=True)
args = parser.parse_args()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send({"status": "ok"})
        else:
            self._send({"ok": True})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self._send({
            "choices": [{
                "message": {"role": "assistant", "content": "fake reply"},
                "finish_reason": "stop",
            }]
        })


print("offloaded 99/99 layers to GPU", flush=True)
print("server listening on", args.port, flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
'''


def wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.15)
    return False


def make_manager(tmp_path: Path, settings) -> LlamaServerManager:
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"not a real model")
    settings.llm_model_path = str(model)
    settings.llm_idle_timeout_s = 2
    settings.llm_start_timeout_s = 20
    settings.llm_request_timeout_s = 10
    events = []
    manager = LlamaServerManager(
        settings,
        on_event=lambda level, message: events.append((level, message)),
        command_override=[
            sys.executable,
            str(script),
            "--port",
            "{port}",
            "--model",
            "{model}",
        ],
    )
    manager.start()
    manager.events = events  # type: ignore[attr-defined]
    return manager


def test_lazy_load_reuse_idle_unload_and_reload(tmp_path, settings):
    manager = make_manager(tmp_path, settings)
    try:
        assert manager.status().state == "unloaded"
        assert manager.chat([{"role": "user", "content": "hi"}]) == "fake reply"
        first = manager.status()
        assert first.state == "loaded (idle)"
        assert first.pid
        assert first.gpu.detected is True
        assert first.gpu.offloaded_layers == 99

        assert manager.chat([{"role": "user", "content": "again"}]) == "fake reply"
        assert manager.status().pid == first.pid, "model should be reused"

        assert wait_until(lambda: manager.status().state == "unloaded", timeout=10)
        assert any("idle for" in message for _, message in manager.events)

        assert manager.chat([{"role": "user", "content": "back"}]) == "fake reply"
        assert manager.status().pid != first.pid
    finally:
        manager.stop()
    assert manager.status().state == "unloaded"


def test_switch_model_stops_previous_server(tmp_path, settings):
    manager = make_manager(tmp_path, settings)
    second = tmp_path / "second.gguf"
    second.write_bytes(b"another fake model")
    try:
        manager.chat([{"role": "user", "content": "hi"}])
        assert manager.loaded
        manager.switch_model(second)
        assert not manager.loaded
        assert manager.status().state == "unloaded"
        manager.chat([{"role": "user", "content": "hi again"}])
        assert manager.status().model == "second.gguf"
    finally:
        manager.stop()


def test_missing_configuration_raises(tmp_path, settings):
    settings.llm_model_path = str(tmp_path / "nope.gguf")
    manager = LlamaServerManager(settings)
    manager.start()
    try:
        assert not manager.loaded
        try:
            manager.chat([{"role": "user", "content": "hi"}])
        except Exception as exc:
            assert "GGUF" in str(exc) or "model" in str(exc).lower()
        else:
            raise AssertionError("expected a model configuration error")
    finally:
        manager.stop()


def test_spawn_discards_stale_gpu_log(tmp_path, settings):
    quiet = FAKE_SERVER.replace(
        'print("offloaded 99/99 layers to GPU", flush=True)', "pass"
    )
    script = tmp_path / "quiet_server.py"
    script.write_text(quiet, encoding="utf-8")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"not a real model")
    settings.llm_model_path = str(model)
    settings.llm_start_timeout_s = 20
    settings.llm_request_timeout_s = 10
    settings.llama_log_path.write_text(
        "I load_tensors: offloaded 99/99 layers to GPU\n", encoding="utf-8"
    )
    manager = LlamaServerManager(
        settings,
        command_override=[
            sys.executable,
            str(script),
            "--port",
            "{port}",
            "--model",
            "{model}",
        ],
    )
    manager.start()
    try:
        manager.chat([{"role": "user", "content": "hi"}])
        assert manager.status().gpu.detected is False
    finally:
        manager.stop()


def test_gpu_offload_requires_a_log_line(tmp_path):
    log = tmp_path / "gpu.log"
    log.write_text(
        "I common_param: device_info:\n"
        "I common_param:   - Vulkan0 : Intel(R) UHD Graphics (8006 MiB, 7350 MiB free)\n"
        "I common_param:   - Vulkan1 : NVIDIA GeForce RTX 4050 Laptop GPU "
        "(5920 MiB, 5152 MiB free)\n"
        "I common_memory_breakdown_print: |   - Vulkan1 (RTX 4050 Laptop GPU) | "
        "5920 = 5150 + 1933 + -1163 |\n"
        "I load_tensors: offloaded 37/37 layers to GPU\n",
        encoding="utf-8",
    )
    status = _detect_gpu(log, 99)
    assert status.detected is True
    assert (status.offloaded_layers, status.total_layers) == (37, 37)
    assert "RTX 4050" in (status.backend or "")
    assert "37/37" in status.as_text()

    log.write_text(
        "I common_param:   - Vulkan1 : NVIDIA GeForce RTX 4050 Laptop GPU "
        "(5920 MiB, 5152 MiB free)\n",
        encoding="utf-8",
    )
    status = _detect_gpu(log, 99)
    assert status.detected is False
    assert "not verified" in status.as_text()
    assert "RTX 4050" in (status.backend or "")

