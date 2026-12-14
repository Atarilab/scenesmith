"""Verify the Articraft tool loop without a live model or Articraft install."""

import unittest

from unittest.mock import Mock, patch

from scenesmith.agent_utils.articraft_codex import ArticraftCodexModel


class TestArticraftCodexModel(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        sessions = patch("scenesmith.agent_utils.articraft_codex.open_codex_session")
        self.addCleanup(sessions.stop)
        self.context = sessions.start().return_value
        self.session = Mock()
        self.session.start_thread.return_value = "thread"
        self.context.__enter__.return_value = (self.session, "/work")
        self.model = ArticraftCodexModel("test-model", "high", 100)
        self.addAsyncCleanup(self.model.close)
        self.messages = [
            {"role": "system", "content": "Build an object"},
            {"role": "user", "content": "A folding chair"},
        ]

    async def test_forward_compile_and_return_result_in_same_turn(self):
        self.session.receive.side_effect = [
            {
                "id": 8,
                "method": "item/tool/call",
                "params": {"callId": "c1", "tool": "compile", "arguments": {}},
            },
            {
                "method": "item/completed",
                "params": {"item": {"type": "agentMessage", "text": "Built"}},
            },
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        tools = [
            {"name": name, "description": name, "parameters": {"type": "object"}}
            for name in ("compile", "shell")
        ]
        response = await self.model.query(self.messages, tools=tools)
        specs = self.session.start_thread.call_args.args[-1]
        self.assertEqual([s["name"] for s in specs], ["compile"])
        self.assertEqual(
            response["tool_calls"], [{"name": "compile", "id": "c1", "arguments": "{}"}]
        )
        self.messages.append({"call_id": "c1", "output": "compiled"})
        self.assertEqual(await self.model.query(self.messages), {"text": "Built"})
        self.session.request.assert_called_once()
        sent = self.session.send.call_args.args[0]
        self.assertEqual(sent["id"], 8)
        self.assertEqual(sent["result"]["contentItems"][0]["text"], "compiled")

    async def test_reject_unexpected_tool(self):
        self.session.receive.return_value = {
            "method": "item/tool/call",
            "params": {"tool": "shell"},
        }
        with self.assertRaisesRegex(RuntimeError, "Unexpected Articraft tool"):
            await self.model.query(self.messages)

    async def test_fail_if_model_changes(self):
        self.session.receive.return_value = {"method": "model/rerouted"}
        with self.assertRaisesRegex(RuntimeError, "rerouted"):
            await self.model.query(self.messages)
