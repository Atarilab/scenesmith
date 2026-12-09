"""Bridge SceneSmith's Agents SDK function tools to a ChatGPT Codex turn."""

import asyncio
import json
import os

from contextlib import ExitStack

from agents import FunctionTool, Model
from agents.items import ModelResponse
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from scenesmith.agent_utils.codex_session import open_codex_session


def uses_codex_planning() -> bool:
    return os.environ.get("SCENESMITH_SCENE_BACKEND") == "codex"


def scene_model(name: str) -> str | Model:
    return CodexSceneModel(name) if uses_codex_planning() else name


def _parts(content, *, tool_result: bool = False) -> list[dict]:
    text_type = "inputText" if tool_result else "text"
    if isinstance(content, str):
        return [{"type": text_type, "text": content}]
    if not isinstance(content, list):
        return [{"type": text_type, "text": json.dumps(content)}]

    parts = []
    for part in content:
        if part.get("type") in ("input_text", "output_text", "text"):
            parts.append({"type": text_type, "text": part["text"]})
        elif part.get("type") in ("input_image", "image_url"):
            url = part["image_url"]
            if isinstance(url, dict):
                url = url["url"]
            if tool_result:
                parts.append({"type": "inputImage", "imageUrl": url})
            else:
                parts.append({"type": "image", "url": url})
    return parts


def _turn_input(items: str | list[dict]) -> list[dict]:
    if isinstance(items, str):
        return _parts(items)
    parts = []
    for item in items:
        item_type = item.get("type")
        role = item.get("role")
        if role:
            parts.append({"type": "text", "text": f"{role.capitalize()} message:"})
            parts.extend(_parts(item.get("content", "")))
        elif item_type == "function_call":
            parts.append(
                {
                    "type": "text",
                    "text": f"Tool call {item['name']}: {item['arguments']}",
                }
            )
        elif item_type == "function_call_output":
            parts.append({"type": "text", "text": "Tool result:"})
            parts.extend(_parts(item["output"]))
    return parts


def _start_turn(session, thread_id, input_items, effort, output_schema=None):
    params = {"threadId": thread_id, "input": _turn_input(input_items)}
    if effort in ("low", "medium", "high", "xhigh"):
        params["effort"] = effort
    if output_schema is not None:
        params["outputSchema"] = output_schema
    session.request("turn/start", params)


def _turn_events(session):
    while True:
        event = session.receive()
        method = event.get("method")
        params = event.get("params", {})
        if method == "model/rerouted":
            raise RuntimeError("Codex rerouted the scene planning request.")
        if method == "turn/completed":
            turn = params["turn"]
            if turn["status"] != "completed":
                error = turn.get("error") or {}
                raise RuntimeError(
                    error.get("message") or f"Codex turn {turn['status']}."
                )
            return
        yield event


def complete_codex_text(model: str, instructions: str, items, effort: str) -> str:
    """Run a text or vision analysis with the signed-in Codex account."""
    with open_codex_session() as (session, workdir):
        thread = session.start_thread(model, workdir, instructions)
        _start_turn(session, thread, items, effort)
        text = ""
        for event in _turn_events(session):
            if event.get("method") == "item/completed":
                item = event["params"]["item"]
                if item["type"] == "agentMessage":
                    text = item["text"]
        if not text:
            raise RuntimeError("Codex completed the analysis without returning text.")
        return text


class CodexSceneModel(Model):
    """Keep the Codex turn open while the Agents SDK executes each tool call."""

    def __init__(self, name: str):
        self.name = name
        self.resources = ExitStack()
        self.session = None
        self.pending = None
        self.last_message = None

    async def get_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        **kwargs,
    ) -> ModelResponse:
        return await asyncio.to_thread(
            self._get_response,
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
        )

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError("SceneSmith uses non-streaming Codex agent runs.")

    def _close(self):
        self.resources.close()
        self.session = None
        self.pending = None
        self.last_message = None

    def _get_response(self, instructions, items, settings, tools, output_schema):
        try:
            self._resume_or_start(instructions, items, settings, tools, output_schema)
            for event in _turn_events(self.session):
                method = event.get("method")
                if method == "item/tool/call":
                    params = event["params"]
                    self.pending = (event["id"], params["callId"])
                    return ModelResponse(
                        output=[
                            ResponseFunctionToolCall(
                                type="function_call",
                                name=params["tool"],
                                arguments=json.dumps(params["arguments"]),
                                call_id=params["callId"],
                            )
                        ],
                        usage=Usage(),
                        response_id=None,
                    )
                if method == "item/completed":
                    item = event["params"]["item"]
                    if item["type"] == "agentMessage":
                        self.last_message = item
            if self.last_message is None:
                raise RuntimeError(
                    "Codex completed the scene turn without returning text."
                )
            item = self.last_message
            self._close()
            return ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id=item["id"],
                        role="assistant",
                        type="message",
                        status="completed",
                        content=[
                            ResponseOutputText(
                                type="output_text", text=item["text"], annotations=[]
                            )
                        ],
                    )
                ],
                usage=Usage(requests=1),
                response_id=None,
            )
        except Exception:
            self._close()
            raise

    def _resume_or_start(self, instructions, items, settings, tools, output_schema):
        if self.pending and not isinstance(items, str):
            request_id, call_id = self.pending
            for item in reversed(items):
                if (
                    item.get("type") == "function_call_output"
                    and item["call_id"] == call_id
                ):
                    self.session.send(
                        {
                            "id": request_id,
                            "result": {
                                "success": True,
                                "contentItems": _parts(
                                    item["output"], tool_result=True
                                ),
                            },
                        }
                    )
                    self.pending = None
                    return

        self._close()
        specs_by_name = {}
        for tool in tools:
            if not isinstance(tool, FunctionTool):
                raise TypeError(
                    "Codex scene planning expects SceneSmith function tools."
                )
            # Match the Agents SDK's last-tool dispatch for duplicate names.
            specs_by_name[tool.name] = {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.params_json_schema,
            }
        specs = list(specs_by_name.values())
        instructions = instructions or "Apply the user's scene instructions."
        if isinstance(settings.tool_choice, str) and any(
            tool["name"] == settings.tool_choice for tool in specs
        ):
            instructions += f"\nCall {settings.tool_choice} first."
        self.session, workdir = self.resources.enter_context(
            open_codex_session(timeout_s=1800)
        )
        thread = self.session.start_thread(self.name, workdir, instructions, specs)
        effort = settings.reasoning.effort if settings.reasoning else None
        schema = (
            output_schema.json_schema()
            if output_schema and not output_schema.is_plain_text()
            else None
        )
        _start_turn(self.session, thread, items, effort, schema)
