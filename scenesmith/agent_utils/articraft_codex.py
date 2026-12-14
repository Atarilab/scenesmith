"""Use the signed-in Codex client as the model for Articraft's native agent.

Run this module with Articraft's Python. Articraft owns the SDK workspace,
generation loop, compilation and physics checks.
"""

import argparse
import asyncio
import json

from contextlib import ExitStack
from pathlib import Path

from scenesmith.agent_utils.codex_session import open_codex_session


class ArticraftCodexModel:
    """Implement Articraft's text Model protocol with Codex dynamic tools."""

    supports_images = False
    allowed_tools = {"read", "write", "edit", "compile"}

    def __init__(self, model: str, effort: str, timeout: float):
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.resources = ExitStack()
        self.pending = None
        self.session = None

    async def close(self):
        self.resources.close()

    async def query(self, messages, *, tools=None):
        if self.pending is not None:
            request_id, call_id = self.pending
            result = messages[-1]
            if result.get("call_id") != call_id:
                raise RuntimeError("Articraft returned an unexpected tool result")
            self.session.send(
                {
                    "id": request_id,
                    "result": {
                        "success": True,
                        "contentItems": [
                            {"type": "inputText", "text": result["output"]}
                        ],
                    },
                }
            )
            self.pending = None
        elif self.session is None:
            self.session, workdir = self.resources.enter_context(
                open_codex_session(timeout_s=self.timeout)
            )
            specs = [
                {
                    "type": "function",
                    "name": tool["name"],
                    "description": tool["description"],
                    "inputSchema": tool["parameters"],
                }
                for tool in tools or []
                if tool["name"] in self.allowed_tools
            ]
            self.thread = self.session.start_thread(
                self.model, workdir, messages[0]["content"], specs
            )
            self._start_turn(messages[1:])
        else:
            # Articraft can request another turn if the workspace is stale.
            self._start_turn(messages[-1:])

        text = ""
        while True:
            event = self.session.receive()
            method = event.get("method")
            params = event.get("params", {})
            if method == "item/tool/call":
                if params["tool"] not in self.allowed_tools:
                    raise RuntimeError("Unexpected Articraft tool")
                self.pending = (event["id"], params["callId"])
                return {
                    "tool_calls": [
                        {
                            "id": params["callId"],
                            "name": params["tool"],
                            "arguments": json.dumps(params["arguments"]),
                        }
                    ]
                }
            if method == "item/completed" and params["item"]["type"] == "agentMessage":
                text = params["item"]["text"]
            if method == "model/rerouted":
                raise RuntimeError("Codex rerouted the Articraft model")
            if method == "turn/completed":
                turn = params["turn"]
                if turn["status"] != "completed":
                    raise RuntimeError(
                        (turn.get("error") or {}).get("message", turn["status"])
                    )
                return {"text": text}

    def _start_turn(self, messages):
        self.session.request(
            "turn/start",
            {
                "threadId": self.thread,
                "effort": self.effort,
                "input": [{"type": "text", "text": m["content"]} for m in messages],
            },
        )


async def main():
    from articraft.agent import Agent
    from articraft.agent.workspace import LocalWorkspace

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("prompt")
    args = parser.parse_args()
    model = ArticraftCodexModel(args.model, args.effort, args.timeout)
    workspace = LocalWorkspace(output_dir=args.output_dir, physics_enabled=True)
    result = await Agent(model, workspace).run(args.prompt)
    if result["status"] != "success":
        raise RuntimeError(result["error"] or "Articraft generation failed")
    print("run:", result["run"])


if __name__ == "__main__":
    asyncio.run(main())
