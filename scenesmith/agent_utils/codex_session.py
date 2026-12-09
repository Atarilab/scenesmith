"""Local JSONL transport for the signed-in Codex app-server."""

import json
import os
import subprocess
import tempfile
import threading

from contextlib import contextmanager


class CodexSession:
    def __init__(self, process: subprocess.Popen[str]):
        assert process.stdin is not None and process.stdout is not None
        self.stdin = process.stdin
        self.stdout = process.stdout
        self.next_id = 1

    def send(self, message: dict) -> None:
        try:
            self.stdin.write(json.dumps(message) + "\n")
            self.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("Codex app-server closed its input.") from exc

    def receive(self) -> dict:
        line = self.stdout.readline()
        if not line:
            raise RuntimeError("Codex app-server exited before the turn completed.")
        return json.loads(line)

    def request(self, method: str, params: dict) -> dict:
        request_id = self.next_id
        self.next_id += 1
        self.send({"method": method, "params": params, "id": request_id})
        while True:
            message = self.receive()
            if message.get("id") != request_id:
                continue
            if "error" in message:
                raise RuntimeError(
                    f"Codex {method} failed: {message['error']['message']}"
                )
            return message["result"]

    def start_thread(
        self,
        model: str,
        workdir: str,
        instructions: str,
        tools: list[dict] | None = None,
    ) -> str:
        self.request(
            "initialize",
            {
                "clientInfo": {
                    "name": "scenesmith",
                    "title": "SceneSmith",
                    "version": "0.1.0",
                },
                "capabilities": {"experimentalApi": bool(tools)},
            },
        )
        self.send({"method": "initialized"})
        account = self.request("account/read", {"refreshToken": False}).get("account")
        if not account or account.get("type") != "chatgpt":
            raise RuntimeError("Sign in to Codex with ChatGPT to run SceneSmith.")
        params = {
            "model": model,
            "modelProvider": "openai",
            "ephemeral": True,
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "cwd": workdir,
            "developerInstructions": instructions,
        }
        if tools:
            params["dynamicTools"] = tools
        thread = self.request("thread/start", params)
        if thread.get("model") != model:
            raise RuntimeError(
                f"Codex selected {thread.get('model')} instead of the requested {model}."
            )
        return thread["thread"]["id"]


@contextmanager
def open_codex_session(*, image_generation: bool = False, timeout_s: float = 300):
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        env.pop(key, None)

    with tempfile.TemporaryDirectory(prefix="scenesmith-codex-") as workdir:
        try:
            process = subprocess.Popen(
                [
                    "codex",
                    "app-server",
                    "--enable" if image_generation else "--disable",
                    "image_generation",
                    "--disable",
                    "shell_tool",
                    "--disable",
                    "apps",
                    "--disable",
                    "hooks",
                    "-c",
                    "mcp_servers={}",
                    "-c",
                    'web_search="disabled"',
                ],
                cwd=workdir,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Install the Codex CLI and sign in with ChatGPT."
            ) from exc

        with process:
            timed_out = threading.Event()

            def kill_on_timeout():
                timed_out.set()
                process.kill()

            timer = threading.Timer(timeout_s, kill_on_timeout)
            timer.start()
            try:
                yield CodexSession(process), workdir
            except RuntimeError as exc:
                if timed_out.is_set():
                    raise TimeoutError(f"Codex turn exceeded {timeout_s:g} s.") from exc
                raise
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.terminate()
