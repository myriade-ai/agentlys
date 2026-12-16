import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from agentlys import Agentlys, APIProvider, Message, MessagePart
from agentlys.compaction import (
    DEFAULT_COMPACTION_PROMPT,
    REPLAY_SUFFIX,
    CompactionHandler,
    TokenThresholdCompaction,
)


def _anthropic_reply(*content):
    """An Anthropic API response; str items become text blocks."""
    from anthropic.types import Message as AnthropicMessage

    blocks = [{"type": "text", "text": c} if isinstance(c, str) else c for c in content]
    return AnthropicMessage.model_validate(
        {
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-4-6",
            "content": blocks,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 10},
        }
    )


class TestCompactionMessagePart(unittest.TestCase):
    """Tests for the compaction MessagePart type."""

    def test_create_compaction_part(self):
        part = MessagePart(type="compaction", content="Summary of conversation")
        self.assertEqual(part.type, "compaction")
        self.assertEqual(part.content, "Summary of conversation")

    def test_message_has_compaction_true(self):
        msg = Message(
            role="user",
            parts=[MessagePart(type="compaction", content="Summary")],
        )
        self.assertTrue(msg.has_compaction)

    def test_message_has_compaction_false(self):
        msg = Message(role="user", content="Hello")
        self.assertFalse(msg.has_compaction)

    def test_reload_keeps_only_the_latest_summary_and_following_turns(self):
        agent = Agentlys(api_key="test")
        history = [
            Message(role="user", parts=[MessagePart(type="compaction", content="old")]),
            Message(role="assistant", content="already summarized"),
            Message(role="user", parts=[MessagePart(type="compaction", content="new")]),
            Message(role="user", content="question"),
            Message(role="assistant", content="answer"),
        ]
        agent.load_messages(history)
        self.assertEqual(
            [msg.parts[0].content for msg in agent.messages],
            ["new", "question", "answer"],
        )

    def test_from_anthropic_dict_parses_compaction(self):
        msg = Message.from_anthropic_dict(
            role="assistant",
            content=[
                {"type": "compaction", "content": "Summary of previous conversation"},
                {"type": "text", "text": "Continuing from where we left off..."},
            ],
        )
        self.assertEqual(len(msg.parts), 2)
        self.assertEqual(msg.parts[0].type, "compaction")
        self.assertEqual(msg.parts[0].content, "Summary of previous conversation")
        self.assertEqual(msg.parts[1].type, "text")

    def test_from_anthropic_dict_compaction_empty_content(self):
        msg = Message.from_anthropic_dict(
            role="assistant",
            content=[{"type": "compaction"}],
        )
        self.assertEqual(len(msg.parts), 1)
        self.assertEqual(msg.parts[0].type, "compaction")
        self.assertEqual(msg.parts[0].content, "")


class TestCompactionRendering(unittest.TestCase):
    """Tests for rendering compaction parts in to_markdown() and to_terminal()."""

    def test_to_markdown_includes_compaction(self):
        msg = Message(
            role="user",
            parts=[MessagePart(type="compaction", content="Summary of conversation")],
        )
        md = msg.to_markdown()
        self.assertIn("[Previous conversation summary]", md)
        self.assertIn("Summary of conversation", md)

    def test_to_markdown_mixed_compaction_and_text(self):
        msg = Message(
            role="user",
            parts=[
                MessagePart(type="compaction", content="Earlier discussion summary"),
                MessagePart(type="text", content="New question here"),
            ],
        )
        md = msg.to_markdown()
        self.assertIn("Earlier discussion summary", md)
        self.assertIn("New question here", md)

    def test_to_markdown_can_omit_image_data(self):
        from PIL import Image as PILImage

        png = PILImage.new("RGB", (8, 8))
        png.format = "PNG"
        msg = Message(
            role="function",
            parts=[
                MessagePart(
                    type="function_result_image",
                    content="ok",
                    function_call_id="c1",
                    image=png,
                ),
                MessagePart(type="image", image=png),
            ],
        )
        inline = msg.to_markdown()
        self.assertIn("data:image/png;base64,", inline)
        self.assertIn("> Result: ok\n", inline)

        # Omitting must not even attempt the encoding: that is the cost
        # being avoided, not just the bytes in the output.
        with patch.object(
            type(msg.parts[0].image), "to_base64", side_effect=AssertionError
        ):
            md = msg.to_markdown(inline_images=False)
        self.assertEqual(
            md,
            "## function\n> Result: ok\n> Result image: [image omitted]\n> Image: [image omitted]\n",
        )

    def test_to_terminal_includes_compaction(self):
        msg = Message(
            role="user",
            parts=[MessagePart(type="compaction", content="Terminal summary test")],
        )
        term = msg.to_terminal()
        self.assertIn("[Previous conversation summary]", term)
        self.assertIn("Terminal summary test", term)


class TestCompactionSerialization(unittest.TestCase):
    """Tests for serializing compaction parts to Anthropic API format."""

    def test_part_to_anthropic_dict_compaction(self):
        from agentlys.providers.anthropic import part_to_anthropic_dict

        part = MessagePart(type="compaction", content="Summary text here")
        result = part_to_anthropic_dict(part)
        self.assertEqual(result["type"], "text")
        self.assertIn("[Previous conversation summary]", result["text"])
        self.assertIn("Summary text here", result["text"])

    def test_message_to_anthropic_dict_with_compaction(self):
        from agentlys.providers.anthropic import message_to_anthropic_dict

        msg = Message(
            role="user",
            parts=[MessagePart(type="compaction", content="Conversation summary")],
        )
        result = message_to_anthropic_dict(msg)
        self.assertEqual(result["role"], "user")
        self.assertEqual(len(result["content"]), 1)
        self.assertEqual(result["content"][0]["type"], "text")
        self.assertIn("Conversation summary", result["content"][0]["text"])


class TestMessageUsage(unittest.TestCase):
    """Tests for Message.usage tracking."""

    def test_usage_default_none(self):
        msg = Message(role="user", content="Hello")
        self.assertIsNone(msg.usage)

    def test_usage_set_on_construction(self):
        msg = Message(
            role="assistant",
            content="Hi",
            usage={"input_tokens": 500, "output_tokens": 100},
        )
        self.assertEqual(msg.usage["input_tokens"], 500)
        self.assertEqual(msg.usage["output_tokens"], 100)

    def test_usage_set_after_construction(self):
        msg = Message(role="assistant", content="Hi")
        msg.usage = {"input_tokens": 1000, "output_tokens": 200}
        self.assertEqual(msg.usage["input_tokens"], 1000)

    def test_usage_set_from_anthropic_provider(self):
        """Verify fetch_async extracts usage from the API response."""
        mock_client = MagicMock()
        agent = Agentlys(instruction="Test", provider=APIProvider.ANTHROPIC)
        agent.messages = [Message(role="user", content="Hello")]
        agent.provider.client = mock_client

        class FakeResponse:
            def to_dict(self):
                return {
                    "role": "assistant",
                    "content": "Hi there",
                    "usage": {"input_tokens": 42000, "output_tokens": 500},
                }

        mock_create = AsyncMock(return_value=FakeResponse())
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                response = loop.run_until_complete(agent.ask_async("Hello"))
            finally:
                loop.close()

        self.assertIsNotNone(response.usage)
        self.assertEqual(response.usage["input_tokens"], 42000)
        self.assertEqual(response.usage["output_tokens"], 500)


class TestTokenThresholdCompactionShouldCompact(unittest.TestCase):
    """Tests for TokenThresholdCompaction.should_compact using message usage."""

    def test_should_compact_true_when_over_threshold(self):
        compaction = TokenThresholdCompaction(token_threshold=1000)
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(role="user", content="Hello"),
            Message(
                role="assistant",
                content="Hi",
                usage={"input_tokens": 1500, "output_tokens": 100},
            ),
        ]

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(compaction.should_compact(agent))
        finally:
            loop.close()

        self.assertTrue(result)

    def test_should_compact_false_when_under_threshold(self):
        compaction = TokenThresholdCompaction(token_threshold=1000)
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(role="user", content="Hello"),
            Message(
                role="assistant",
                content="Hi",
                usage={"input_tokens": 500, "output_tokens": 50},
            ),
        ]

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(compaction.should_compact(agent))
        finally:
            loop.close()

        self.assertFalse(result)

    def test_should_compact_false_when_no_usage(self):
        """When no message has usage data (e.g. first call), return False."""
        compaction = TokenThresholdCompaction(token_threshold=1000)
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [Message(role="user", content="Hello")]

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(compaction.should_compact(agent))
        finally:
            loop.close()

        self.assertFalse(result)

    def test_should_compact_uses_most_recent_usage(self):
        """should_compact checks the most recent message with usage, not the first."""
        compaction = TokenThresholdCompaction(token_threshold=5000)
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(role="user", content="Hello"),
            Message(
                role="assistant",
                content="Hi",
                usage={"input_tokens": 1000, "output_tokens": 50},
            ),
            Message(role="user", content="More context..."),
            Message(
                role="assistant",
                content="Response",
                usage={"input_tokens": 8000, "output_tokens": 200},
            ),
        ]

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(compaction.should_compact(agent))
        finally:
            loop.close()

        self.assertTrue(result)

    def test_should_compact_false_when_documents_keep_usage_over_threshold(self):
        """Preserved documents are a fixed token floor: right after a
        compaction, usage over the threshold must not re-trigger compaction."""
        from agentlys.model import Document

        compaction = TokenThresholdCompaction(token_threshold=1000)
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(
                role="user",
                parts=[
                    MessagePart(type="compaction", content="Summary of history"),
                    MessagePart(
                        type="document",
                        document=Document(b"%PDF-1.4 payload", name="report.pdf"),
                    ),
                ],
            ),
            Message(role="user", content="Next question"),
            # The document alone keeps input tokens over the threshold
            Message(
                role="assistant",
                content="Answer",
                usage={"input_tokens": 5000, "output_tokens": 100},
            ),
        ]

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(compaction.should_compact(agent))
        finally:
            loop.close()

        self.assertFalse(result)

    def test_should_compact_true_when_growth_after_compaction_exceeds_threshold(self):
        """After a compaction, only growth beyond the post-compaction floor
        counts toward the threshold."""
        compaction = TokenThresholdCompaction(token_threshold=1000)
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(
                role="user",
                parts=[MessagePart(type="compaction", content="Summary of history")],
            ),
            # Post-compaction floor: 5000 tokens (summary + preserved documents)
            Message(
                role="assistant",
                content="Answer",
                usage={"input_tokens": 5000, "output_tokens": 100},
            ),
            Message(role="user", content="More discussion..."),
            # Conversation grew 1500 tokens beyond the floor: over threshold
            Message(
                role="assistant",
                content="Answer",
                usage={"input_tokens": 6500, "output_tokens": 100},
            ),
        ]

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(compaction.should_compact(agent))
        finally:
            loop.close()

        self.assertTrue(result)


class TestTokenThresholdCompactionCompact(unittest.TestCase):
    """Tests for TokenThresholdCompaction.compact."""

    def test_compact_replaces_all_messages_with_summary(self):
        compaction = TokenThresholdCompaction()
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(role="user", content="First message"),
            Message(role="assistant", content="First response"),
            Message(role="user", content="Second message"),
            Message(role="assistant", content="Second response"),
        ]

        mock_response = _anthropic_reply("<summary>Conversation summary here</summary>")

        # compact() reuses provider.client, so mock that instead of AsyncAnthropic
        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = AsyncMock(return_value=mock_response)

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(compaction.compact(agent))
        finally:
            loop.close()

        # Should have only the compaction message
        self.assertEqual(len(agent.messages), 1)
        self.assertTrue(agent.messages[0].has_compaction)
        self.assertEqual(
            agent.messages[0].parts[0].content, "Conversation summary here"
        )

    def test_compact_does_not_inline_images_in_summary_prompt(self):
        """Images are described, never base64-inlined, in the summary request.

        A chart-heavy conversation rendered with inline data URLs blew past
        the summary model's context (2.1M tokens for a 130k-token history),
        so compaction — the thing meant to free context — failed the turn.
        (Summary with another model: the conversation's own model replays
        the request, images included, from the prompt cache.)
        """
        from PIL import Image as PILImage

        compaction = TokenThresholdCompaction(summary_model="claude-haiku-4-5")
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        png = PILImage.new("RGB", (64, 64), color="white")
        png.format = "PNG"
        agent.messages = [
            Message(role="user", content="Plot it"),
            Message(
                role="assistant",
                parts=[
                    MessagePart(
                        type="function_call",
                        function_call={"name": "plot", "arguments": {}},
                        function_call_id="c1",
                    )
                ],
            ),
            Message(
                role="function",
                parts=[
                    MessagePart(
                        type="function_result_image",
                        content='{"chart_id": "abc"}',
                        function_call_id="c1",
                        image=png,
                    )
                ],
            ),
            Message(role="user", parts=[MessagePart(type="image", image=png)]),
        ]

        mock_response = _anthropic_reply("summary")
        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = AsyncMock(return_value=mock_response)

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(compaction.compact(agent))
        finally:
            loop.close()

        prompt = agent.provider.client.messages.create.call_args.kwargs["messages"][0][
            "content"
        ]
        self.assertNotIn("base64", prompt)
        self.assertIn('{"chart_id": "abc"}', prompt)
        self.assertIn("[image omitted]", prompt)

    def test_compact_preserves_document_attachments(self):
        """Documents survive compaction: the text history is summarized but
        document parts are re-attached so the model keeps access to them."""
        from agentlys.model import Document

        compaction = TokenThresholdCompaction()
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        pdf = Document(b"%PDF-1.4 payload", name="report.pdf")
        agent.messages = [
            Message(
                role="user",
                parts=[
                    MessagePart(type="text", content="Summarize this report"),
                    MessagePart(type="document", document=pdf),
                ],
            ),
            Message(role="assistant", content="The report says X."),
            # Same document attached twice: must be deduplicated
            Message(
                role="user",
                parts=[MessagePart(type="document", document=pdf)],
            ),
        ]

        mock_response = _anthropic_reply("<summary>Discussed report.pdf</summary>")

        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = AsyncMock(return_value=mock_response)

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(compaction.compact(agent))
        finally:
            loop.close()

        self.assertEqual(len(agent.messages), 1)
        msg = agent.messages[0]
        self.assertTrue(msg.has_compaction)
        self.assertEqual(msg.parts[0].content, "Discussed report.pdf")
        doc_parts = [p for p in msg.parts if p.type == "document"]
        self.assertEqual(len(doc_parts), 1)  # deduplicated
        self.assertEqual(doc_parts[0].document.name, "report.pdf")
        self.assertEqual(doc_parts[0].document.data, b"%PDF-1.4 payload")

    def test_compact_skips_when_no_messages(self):
        compaction = TokenThresholdCompaction()
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = []

        with patch("anthropic.AsyncAnthropic"):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(compaction.compact(agent))
            finally:
                loop.close()

        self.assertEqual(len(agent.messages), 0)

    def test_compact_skips_empty_messages(self):
        """Compaction should not crash on messages with no parts (e.g. after thinking removal)."""
        compaction = TokenThresholdCompaction()
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(role="user", content="Hello"),
            Message(role="assistant", parts=[]),  # empty after thinking removal
            Message(role="user", content="Follow up"),
            Message(role="assistant", content="Response"),
        ]

        mock_response = _anthropic_reply("<summary>Summary</summary>")

        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = AsyncMock(return_value=mock_response)

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(compaction.compact(agent))
        finally:
            loop.close()

        self.assertEqual(len(agent.messages), 1)
        self.assertTrue(agent.messages[0].has_compaction)

    def test_compact_extracts_summary_without_tags(self):
        """When the model doesn't use summary tags, use the full response."""
        compaction = TokenThresholdCompaction()
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(role="user", content="First"),
            Message(role="assistant", content="Response 1"),
            Message(role="user", content="Second"),
            Message(role="assistant", content="Response 2"),
        ]

        mock_response = _anthropic_reply("Plain summary without tags")

        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = AsyncMock(return_value=mock_response)

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(compaction.compact(agent))
        finally:
            loop.close()

        self.assertEqual(
            agent.messages[0].parts[0].content, "Plain summary without tags"
        )

    def test_compact_uses_custom_instructions(self):
        custom_prompt = "Preserve all code snippets verbatim."
        compaction = TokenThresholdCompaction(
            instructions=custom_prompt, summary_model="claude-haiku-4-5"
        )
        agent = Agentlys(
            instruction="Test", provider=APIProvider.ANTHROPIC, compaction=compaction
        )
        agent.messages = [
            Message(role="user", content="First"),
            Message(role="assistant", content="Response"),
            Message(role="user", content="Second"),
            Message(role="assistant", content="Response 2"),
        ]

        mock_response = _anthropic_reply("<summary>Code preserved</summary>")

        mock_create = AsyncMock(return_value=mock_response)
        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = mock_create

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(compaction.compact(agent))
        finally:
            loop.close()

        # Verify custom prompt was used
        call_args = mock_create.call_args
        user_content = call_args.kwargs["messages"][0]["content"]
        self.assertIn(custom_prompt, user_content)
        self.assertNotIn(DEFAULT_COMPACTION_PROMPT, user_content)


class TestCompactionIntegrationWithAskAsync(unittest.TestCase):
    """Tests that compaction is triggered in ask_async when configured."""

    def setUp(self):
        self.mock_anthropic_client = MagicMock()

    def _make_fake_response(self, content="Hi there", input_tokens=100):
        class FakeResponse:
            def to_dict(self_inner):
                return {
                    "role": "assistant",
                    "content": content,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": 50,
                    },
                }

        return FakeResponse()

    def test_compaction_triggered_in_ask_async(self):
        """When should_compact returns True, compact is called before the LLM call."""
        mock_compaction = MagicMock()
        mock_compaction.should_compact = AsyncMock(return_value=True)
        mock_compaction.compact = AsyncMock()

        agent = Agentlys(
            instruction="Test",
            provider=APIProvider.ANTHROPIC,
            compaction=mock_compaction,
        )
        agent.messages = [Message(role="user", content="Hello")]
        agent.provider.client = self.mock_anthropic_client

        mock_create = AsyncMock(return_value=self._make_fake_response())
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(agent.ask_async("Hello"))
            finally:
                loop.close()

        mock_compaction.should_compact.assert_called_once_with(agent)
        mock_compaction.compact.assert_called_once_with(agent)

    def test_compaction_not_triggered_when_under_threshold(self):
        """When should_compact returns False, compact is NOT called."""
        mock_compaction = MagicMock()
        mock_compaction.should_compact = AsyncMock(return_value=False)
        mock_compaction.compact = AsyncMock()

        agent = Agentlys(
            instruction="Test",
            provider=APIProvider.ANTHROPIC,
            compaction=mock_compaction,
        )
        agent.messages = [Message(role="user", content="Hello")]
        agent.provider.client = self.mock_anthropic_client

        mock_create = AsyncMock(return_value=self._make_fake_response())
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(agent.ask_async("Hello"))
            finally:
                loop.close()

        mock_compaction.should_compact.assert_called_once()
        mock_compaction.compact.assert_not_called()

    def test_no_compaction_when_not_configured(self):
        """When compaction is None, no compaction check happens."""
        agent = Agentlys(
            instruction="Test",
            provider=APIProvider.ANTHROPIC,
        )
        agent.messages = [Message(role="user", content="Hello")]
        agent.provider.client = self.mock_anthropic_client

        mock_create = AsyncMock(return_value=self._make_fake_response())
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(agent.ask_async("Hello"))
            finally:
                loop.close()

        self.assertEqual(result.content, "Hi there")

    def test_usage_available_on_response_message(self):
        """After ask_async, the response Message should carry usage data."""
        agent = Agentlys(
            instruction="Test",
            provider=APIProvider.ANTHROPIC,
        )
        agent.messages = [Message(role="user", content="Hello")]
        agent.provider.client = self.mock_anthropic_client

        mock_create = AsyncMock(
            return_value=self._make_fake_response(input_tokens=42000)
        )
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(agent.ask_async("Hello"))
            finally:
                loop.close()

        self.assertIsNotNone(result.usage)
        self.assertEqual(result.usage["input_tokens"], 42000)


class TestCompactionMidToolExchange(unittest.TestCase):
    """Compaction must not run mid tool_use/tool_result exchange.

    Wiping history while the next message is a tool_result, or while the
    last message ends with an unanswered tool_use, would orphan the
    tool_use_id and the API would reject the next request with:
    "tool_result block must have a corresponding tool_use block".
    """

    def _make_agent(self):
        mock_compaction = MagicMock()
        mock_compaction.should_compact = AsyncMock(return_value=True)
        mock_compaction.compact = AsyncMock()
        agent = Agentlys(
            instruction="Test",
            provider=APIProvider.ANTHROPIC,
            compaction=mock_compaction,
        )
        agent.provider.client = MagicMock()
        return agent, mock_compaction

    def _fake_response(self):
        class FakeResponse:
            def to_dict(self):
                return {
                    "role": "assistant",
                    "content": "Hi",
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                }

        return FakeResponse()

    def test_skips_compaction_when_next_message_is_function_result(self):
        agent, mock_compaction = self._make_agent()
        agent.messages = [
            Message(role="user", content="Hi"),
            Message(
                role="assistant",
                parts=[
                    MessagePart(
                        type="function_call",
                        function_call={"name": "f", "arguments": "{}"},
                        function_call_id="toolu_1",
                    )
                ],
            ),
        ]
        tool_result = Message(
            role="function",
            parts=[
                MessagePart(
                    type="function_result",
                    content="result",
                    function_call_id="toolu_1",
                )
            ],
        )

        mock_create = AsyncMock(return_value=self._fake_response())
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(agent.ask_async(tool_result))
            finally:
                loop.close()

        mock_compaction.compact.assert_not_called()
        # Tool result was still appended; assistant tool_use is preserved.
        self.assertEqual(agent.messages[1].parts[0].function_call_id, "toolu_1")
        self.assertIn(tool_result, agent.messages)

    def test_skips_compaction_when_last_message_has_pending_tool_use(self):
        agent, mock_compaction = self._make_agent()
        agent.messages = [
            Message(role="user", content="Hi"),
            Message(
                role="assistant",
                parts=[
                    MessagePart(
                        type="function_call",
                        function_call={"name": "f", "arguments": "{}"},
                        function_call_id="toolu_1",
                    )
                ],
            ),
        ]

        mock_create = AsyncMock(return_value=self._fake_response())
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(agent.ask_async())
            finally:
                loop.close()

        mock_compaction.compact.assert_not_called()

    def test_compaction_runs_for_normal_user_message(self):
        agent, mock_compaction = self._make_agent()
        agent.messages = [
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Hello"),
        ]

        mock_create = AsyncMock(return_value=self._fake_response())
        with patch.object(agent.provider.client.messages, "create", mock_create):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(agent.ask_async("Follow-up"))
            finally:
                loop.close()

        mock_compaction.compact.assert_called_once_with(agent)


class TestSummaryWithoutText(unittest.TestCase):
    """DEV-1304: the summarizer spent the whole ``max_tokens`` thinking.

    With adaptive thinking on the summary call, a long conversation can make
    the model think past ``max_tokens`` before writing any text. The API then
    answers ``stop_reason="max_tokens"`` with a single thinking block — the
    exact shape reproduced live on claude-opus-4-6 at ``max_tokens=4096``.
    """

    def _thinking_only_response(self):
        from anthropic.types import Message as AnthropicMessage

        return AnthropicMessage.model_validate(
            {
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-6",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Let me reconcile H0...",
                        "signature": "EqQBCkgIBxABGAIiQ",
                    }
                ],
                "stop_reason": "max_tokens",
                "stop_sequence": None,
                "usage": {"input_tokens": 131_072, "output_tokens": 4096},
            }
        )

    def test_turn_survives_summary_without_text(self):
        agent = Agentlys(
            instruction="Test",
            provider=APIProvider.ANTHROPIC,
            compaction=TokenThresholdCompaction(token_threshold=100),
        )
        earlier_summary = Message(
            role="user", parts=[MessagePart(type="compaction", content="Earlier")]
        )
        history = [
            earlier_summary,
            Message(
                role="assistant",
                content="Resuming",
                usage={"input_tokens": 1_000, "output_tokens": 10},
            ),
            Message(role="user", content="Question"),
            Message(
                role="assistant",
                content="Answer",
                usage={"input_tokens": 50_000, "output_tokens": 10},
            ),
        ]
        agent.messages = list(history)
        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = AsyncMock(
            return_value=self._thinking_only_response()
        )
        reply = Message(role="assistant", content="Next answer")

        async def fake_stream(**kwargs):
            yield {"type": "message", "message": reply}

        async def run():
            with patch.object(agent.provider, "fetch_stream_async", fake_stream):
                return [e async for e in agent.ask_stream_async("Next question")]

        loop = asyncio.new_event_loop()
        try:
            events = loop.run_until_complete(run())
        finally:
            loop.close()

        # The turn completes and the history is intact, with the new exchange.
        self.assertEqual(agent.messages[: len(history)], history)
        self.assertEqual(agent.messages[-1], reply)
        # The earlier summary must not be re-emitted as a fresh compaction:
        # callers persist it, and a copy at the end of the stored conversation
        # would make the next load drop everything before it.
        self.assertNotIn("compaction_message", [e["type"] for e in events])


class TestCompactionFromPromptCache(unittest.TestCase):
    """With the conversation's own model, the summary request is the
    conversation's next request plus the prompt, so it reads the cache."""

    PROMPT = "Summarize."

    def _agent(self):
        agent = Agentlys(
            instruction="Test",
            provider=APIProvider.ANTHROPIC,
            thinking={"type": "adaptive"},
            effort="high",
            compaction=TokenThresholdCompaction(instructions=self.PROMPT),
        )

        def lookup(key: str) -> str:
            """Look a key up.

            Args:
                key: the key
            """
            return key

        agent.add_function(lookup)
        agent.messages = [
            Message(role="user", content="Find a"),
            Message(
                role="assistant",
                parts=[
                    MessagePart(
                        type="function_call",
                        function_call={"name": "lookup", "arguments": {"key": "a"}},
                        function_call_id="t1",
                    )
                ],
            ),
            Message(role="function", content="a", function_call_id="t1", name="lookup"),
            Message(role="assistant", content="Found a"),
        ]
        return agent

    def _create(self, agent, reply):
        calls = []

        async def create(**kwargs):
            calls.append((kwargs, list(agent.messages)))
            return reply

        agent.provider.client = MagicMock()
        agent.provider.client.messages.create = create
        return calls

    def test_summary_request_is_the_next_request_plus_the_prompt(self):
        agent = self._agent()
        history = list(agent.messages)
        calls = self._create(agent, _anthropic_reply("<summary>S</summary>"))

        asyncio.run(agent.compaction.compact(agent))
        summary_request, messages_during_call = calls[0]
        # The prompt never enters the history, and the summary replaces it.
        self.assertEqual(messages_during_call, history)
        self.assertEqual(len(agent.messages), 1)
        self.assertEqual(agent.messages[0].parts[0].content, "S")

        agent.messages = list(history)
        agent.compaction = None
        asyncio.run(agent.ask_async(f"{self.PROMPT}\n\n{REPLAY_SUFFIX}"))
        next_request, _ = calls[1]

        # Only the output budget differs; it is not part of the cache key.
        self.assertEqual(summary_request.pop("max_tokens"), 16_000)
        next_request.pop("max_tokens")
        self.assertEqual(summary_request, next_request)

    def test_tool_call_instead_of_summary_keeps_the_conversation(self):
        agent = self._agent()
        history = list(agent.messages)
        tool_use = {"type": "tool_use", "id": "t2", "name": "lookup", "input": {}}
        self._create(agent, _anthropic_reply("Let me check.", tool_use))

        asyncio.run(agent.compaction.compact(agent))

        self.assertEqual(agent.messages, history)


class TestCustomCompactionHandler(unittest.TestCase):
    """Tests for using a custom CompactionHandler."""

    def test_custom_handler_satisfies_protocol(self):
        class MyCompactor:
            async def should_compact(self, chat):
                return len(chat.messages) > 10

            async def compact(self, chat):
                from agentlys.model import Message, MessagePart

                chat.messages = [
                    Message(
                        role="user",
                        parts=[
                            MessagePart(type="compaction", content="Custom summary")
                        ],
                    )
                ] + chat.messages[-2:]

        compactor = MyCompactor()
        self.assertIsInstance(compactor, CompactionHandler)


if __name__ == "__main__":
    unittest.main()
