"""The native Anthropic adapter: request, response and stream translation."""

import gzip
import json

import openai
import pytest
from conftest import chat_completion, sse

import routehub as rh
from routehub import anthropic
from routehub._http import httpx

CACHE = {"type": "ephemeral"}


def build(messages, drop_params=False, extras=None, **params):
    return anthropic.build_request(
        "claude-sonnet-4-6",
        messages,
        params,
        extras or {},
        drop_params,
    )[0]


def message_response(content, stop_reason="end_turn", usage=None):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": stop_reason,
        "usage": usage or {"input_tokens": 10, "output_tokens": 5},
    }


class TestBuildRequest:
    def test_system_messages_are_hoisted_with_cache_markers(self):
        body = build(
            [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "Be brief.",
                            "cache_control": CACHE,
                        }
                    ],
                },
                {"role": "developer", "content": "Use metric units."},
                {"role": "user", "content": "Hi"},
            ]
        )
        assert body["system"] == [
            {
                "type": "text",
                "text": "Be brief.",
                "cache_control": CACHE,
            },
            {"type": "text", "text": "Use metric units."},
        ]
        assert body["messages"] == [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hi"}],
            }
        ]
        assert body["max_tokens"] == anthropic.DEFAULT_MAX_TOKENS

    def test_message_level_cache_markers_reach_the_last_block(self):
        body = build(
            [
                {
                    "role": "system",
                    "content": "Handbook",
                    "cache_control": CACHE,
                },
                {
                    "role": "user",
                    "content": "Which?",
                    "cache_control": CACHE,
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "t1", "function": {"name": "a"}}
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "content": "Policy 7",
                    "cache_control": CACHE,
                },
            ]
        )
        assert body["system"] == [
            {
                "type": "text",
                "text": "Handbook",
                "cache_control": CACHE,
            }
        ]
        user, _, results = body["messages"]
        assert user["content"] == [
            {"type": "text", "text": "Which?", "cache_control": CACHE}
        ]
        assert results["content"][0]["cache_control"] == CACHE

    def test_images_become_base64_or_url_sources(self):
        body = build(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,AAAA"
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://example.com/cat.jpg"
                            },
                        },
                    ],
                }
            ]
        )
        blocks = body["messages"][0]["content"]
        assert blocks[1] == {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "AAAA",
            },
        }
        assert blocks[2] == {
            "type": "image",
            "source": {
                "type": "url",
                "url": "https://example.com/cat.jpg",
            },
        }

    def test_file_urls_become_url_document_sources(self):
        url = "https://example.com/report.pdf"
        body = build(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "file", "file": {"file_id": url}},
                        {"type": "file", "file": {"file_data": url}},
                        {
                            "type": "file",
                            "file": {"file_id": "file_011"},
                        },
                        {
                            "type": "file",
                            "file": {
                                "file_data": "JVBERi0=",
                                "file_id": url,
                            },
                        },
                    ],
                }
            ]
        )
        assert [
            b["source"] for b in body["messages"][0]["content"]
        ] == [
            {"type": "url", "url": url},
            {"type": "url", "url": url},
            {"type": "file", "file_id": "file_011"},
            {
                "type": "base64",
                "media_type": "application/pdf",
                "data": "JVBERi0=",
            },
        ]

    def test_empty_text_blocks_are_dropped(self):
        body = build(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ""},
                        {"type": "text", "text": "x"},
                    ],
                }
            ]
        )
        assert body["messages"][0]["content"] == [
            {"type": "text", "text": "x"}
        ]

    def test_tool_calls_and_results_round_trip(self):
        body = build(
            [
                {
                    "role": "user",
                    "content": "Weather in Paris and Rome?",
                },
                {
                    "role": "assistant",
                    "content": None,
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "Two calls.",
                            "signature": "sig",
                        }
                    ],
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        },
                        {
                            "id": "t2",
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "arguments": "not json",
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "content": "Sunny",
                },
                {
                    "role": "tool",
                    "tool_call_id": "t2",
                    "content": [
                        {
                            "type": "text",
                            "text": "Rain",
                            "cache_control": CACHE,
                        }
                    ],
                },
            ]
        )
        assistant = body["messages"][1]
        assert assistant["content"][0] == {
            "type": "thinking",
            "thinking": "Two calls.",
            "signature": "sig",
        }
        assert assistant["content"][1] == {
            "type": "tool_use",
            "id": "t1",
            "name": "weather",
            "input": {"city": "Paris"},
        }
        assert assistant["content"][2]["input"] == {}
        results = body["messages"][2]
        assert len(body["messages"]) == 3
        assert results["role"] == "user"
        assert results["content"][0] == {
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": [{"type": "text", "text": "Sunny"}],
        }
        assert results["content"][1]["content"] == [
            {"type": "text", "text": "Rain", "cache_control": CACHE}
        ]

    def test_tools_and_tool_choice_translate(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "a",
                    "description": "A tool",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {"name": "b", "parameters": None},
                "cache_control": CACHE,
            },
        ]
        body = build(
            [{"role": "user", "content": "Go"}],
            tools=tools,
            tool_choice="required",
            parallel_tool_calls=False,
        )
        assert body["tools"][0] == {
            "name": "a",
            "description": "A tool",
            "input_schema": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
            },
        }
        assert body["tools"][1] == {
            "name": "b",
            "input_schema": {"type": "object", "properties": {}},
            "cache_control": CACHE,
        }
        assert body["tool_choice"] == {
            "type": "any",
            "disable_parallel_tool_use": True,
        }

    @pytest.mark.parametrize(
        "choice, expected",
        [
            ("auto", {"type": "auto"}),
            ("none", {"type": "none"}),
            (
                {"type": "function", "function": {"name": "a"}},
                {"type": "tool", "name": "a"},
            ),
        ],
    )
    def test_tool_choice_values(self, choice, expected):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "a",
                    "parameters": {"type": "object"},
                },
            }
        ]
        assert (
            build(
                [{"role": "user", "content": "Go"}],
                tools=tools,
                tool_choice=choice,
            )["tool_choice"]
            == expected
        )

    def test_reasoning_effort_becomes_thinking_budget(self):
        body = build(
            [{"role": "user", "content": "Think"}],
            reasoning_effort="medium",
            max_tokens=1000,
        )
        assert body["thinking"] == {
            "type": "enabled",
            "budget_tokens": 2048,
        }
        assert body["max_tokens"] == 2048 + 1024

    @pytest.mark.parametrize(
        "model",
        ["claude-sonnet-5-5", "claude-fable-5-1", "claude-opus-4-8"],
    )
    def test_reasoning_effort_becomes_adaptive_thinking(self, model):
        body, _ = anthropic.build_request(
            model,
            [{"role": "user", "content": "Think"}],
            {"reasoning_effort": "minimal", "max_tokens": 1000},
            {"output_config": {"format": {"type": "json_schema"}}},
            False,
        )
        assert body["thinking"] == {"type": "adaptive"}
        assert body["output_config"] == {
            "effort": "low",
            "format": {"type": "json_schema"},
        }
        assert body["max_tokens"] == 1000

    def test_reasoning_effort_none_sends_no_thinking(self):
        assert "thinking" not in build(
            [{"role": "user", "content": "Hi"}],
            reasoning_effort="none",
        )

    def test_explicit_thinking_wins(self):
        body = build(
            [{"role": "user", "content": "Hi"}],
            reasoning_effort="high",
            max_tokens=20000,
            extras={
                "thinking": {"type": "enabled", "budget_tokens": 5000}
            },
        )
        assert body["thinking"]["budget_tokens"] == 5000
        assert body["max_tokens"] == 20000

    @pytest.mark.parametrize(
        "model", ["claude-opus-4-7", "claude-opus-5-5"]
    )
    def test_drop_params_turns_a_thinking_budget_adaptive(
        self, model
    ):
        def request(drop_params):
            return anthropic.build_request(
                model,
                [{"role": "user", "content": "Think"}],
                {"reasoning_effort": "low", "max_tokens": 1000},
                {
                    "thinking": {
                        "type": "enabled",
                        "budget_tokens": 4000,
                        "display": "summarized",
                    }
                },
                drop_params,
            )[0]

        body = request(True)
        assert body["thinking"] == {
            "type": "adaptive",
            "display": "summarized",
        }
        assert body["output_config"] == {"effort": "low"}
        assert body["max_tokens"] == 1000
        assert request(False)["thinking"]["budget_tokens"] == 4000

    @pytest.mark.parametrize(
        ("output_config", "expected"),
        [
            (None, {"effort": "high"}),
            ({"effort": "low"}, {"effort": "low"}),
        ],
    )
    def test_reasoning_effort_sets_effort_for_explicit_adaptive_thinking(
        self, output_config, expected
    ):
        extras = {"thinking": {"type": "adaptive"}}
        if output_config:
            extras["output_config"] = output_config
        body, _ = anthropic.build_request(
            "claude-opus-4-8",
            [{"role": "user", "content": "Think"}],
            {"reasoning_effort": "high", "max_tokens": 1000},
            extras,
            False,
        )
        assert body["thinking"] == {"type": "adaptive"}
        assert body["output_config"] == expected

    def test_drop_params_removes_thinking_for_old_models(self):
        body, _ = anthropic.build_request(
            "claude-3-5-haiku-20241022",
            [{"role": "user", "content": "Hi"}],
            {"reasoning_effort": "low"},
            {},
            True,
        )
        assert "thinking" not in body

    def test_sampling_parameters(self):
        body = build(
            [{"role": "user", "content": "Hi"}],
            temperature=1.7,
            stop="END",
            user="u-1",
            max_completion_tokens=50,
        )
        assert body["temperature"] == 1.0
        assert body["stop_sequences"] == ["END"]
        assert body["metadata"] == {"user_id": "u-1"}
        assert body["max_tokens"] == 50

    def test_drop_params_drops_top_p_alongside_temperature(self):
        assert "top_p" not in build(
            [{"role": "user", "content": "Hi"}],
            drop_params=True,
            temperature=0.5,
            top_p=0.9,
        )
        assert (
            build(
                [{"role": "user", "content": "Hi"}],
                temperature=0.5,
                top_p=0.9,
            )["top_p"]
            == 0.9
        )

    @pytest.mark.parametrize(
        "model",
        ["claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-4-7"],
    )
    def test_sampling_parameters_are_refused_by_new_models(
        self, model
    ):
        def request(drop_params):
            return anthropic.build_request(
                model,
                [{"role": "user", "content": "Hi"}],
                {"temperature": 0.2, "top_p": 0.9},
                {"top_k": 5},
                drop_params,
            )[0]

        body = request(True)
        assert not {"temperature", "top_p", "top_k"} & body.keys()
        with pytest.raises(
            rh.UnsupportedParamsError,
            match="temperature, top_p, top_k",
        ):
            request(False)
        old = build(
            [{"role": "user", "content": "Hi"}],
            extras={"top_k": 5},
            temperature=0.2,
            top_p=0.9,
        )
        assert (old["temperature"], old["top_p"], old["top_k"]) == (
            0.2,
            0.9,
            5,
        )

    def test_thinking_limits_sampling_and_forced_tool_choice(self):
        turns = [{"role": "user", "content": "Go"}]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "a",
                    "parameters": {"type": "object"},
                },
            }
        ]
        params = {
            "reasoning_effort": "low",
            "temperature": 0.2,
            "top_p": 0.9,
            "tools": tools,
            "tool_choice": "required",
        }
        body = build(turns, True, {"top_k": 5}, **params)
        assert not {"temperature", "top_p", "top_k"} & body.keys()
        assert body["tool_choice"] == {"type": "auto"}
        with pytest.raises(
            rh.UnsupportedParamsError,
            match="temperature, top_p, top_k with thinking on",
        ):
            build(turns, False, {"top_k": 5}, **params)
        with pytest.raises(
            rh.UnsupportedParamsError, match="forced tool_choice"
        ):
            build(
                turns,
                reasoning_effort="low",
                tools=tools,
                tool_choice="required",
            )
        body = build(
            turns, reasoning_effort="low", temperature=1, top_p=0.95
        )
        assert (body["temperature"], body["top_p"]) == (1.0, 0.95)
        body = build(
            turns,
            extras={"thinking": {"type": "adaptive"}},
            tools=tools,
            tool_choice="required",
        )
        assert body["tool_choice"] == {"type": "any"}

    def test_extras_respect_drop_params(self):
        extras = {"top_k": 5, "unknown_field": 1}
        assert build(
            [{"role": "user", "content": "Hi"}],
            drop_params=True,
            extras=extras,
        ) == {
            **build([{"role": "user", "content": "Hi"}]),
            "top_k": 5,
        }
        assert (
            build([{"role": "user", "content": "Hi"}], extras=extras)[
                "unknown_field"
            ]
            == 1
        )

    def test_web_search_options_add_the_web_search_tool(self):
        tool = {"type": "function", "function": {"name": "a"}}
        body = build(
            [{"role": "user", "content": "News?"}],
            tools=[tool],
            web_search_options={
                "search_context_size": "high",
                "user_location": {
                    "type": "approximate",
                    "approximate": {"city": "Paris", "country": "FR"},
                },
            },
        )
        assert [t["name"] for t in body["tools"]] == [
            "a",
            "web_search",
        ]
        assert body["tools"][1] == {
            "type": "web_search_20250305",
            "name": "web_search",
            "user_location": {
                "type": "approximate",
                "city": "Paris",
                "country": "FR",
            },
            "max_uses": 10,
        }
        assert build(
            [{"role": "user", "content": "News?"}],
            web_search_options={},
        )["tools"] == [
            {"type": "web_search_20250305", "name": "web_search"}
        ]

    @pytest.mark.parametrize(
        "model", ["claude-sonnet-4-6", "claude-opus-5"]
    )
    def test_json_schema_uses_forced_tool(self, model):
        fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": "x",
                "schema": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}},
                },
            },
        }
        body, json_mode = anthropic.build_request(
            model,
            [{"role": "user", "content": "Hi"}],
            {"response_format": fmt},
            {},
            False,
        )
        assert json_mode
        assert body["tools"][-1]["name"] == anthropic.JSON_TOOL_NAME
        assert body["tool_choice"] == {
            "type": "tool",
            "name": anthropic.JSON_TOOL_NAME,
        }

    @pytest.mark.parametrize(
        "thinking, forced",
        [
            ({"type": "disabled"}, True),
            ({"type": "enabled", "budget_tokens": 1024}, False),
            ({"type": "adaptive"}, False),
        ],
    )
    def test_json_tool_is_forced_unless_thinking_is_on(
        self, thinking, forced
    ):
        body = build(
            [{"role": "user", "content": "Hi"}],
            extras={"thinking": thinking},
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "x",
                    "schema": {"type": "object"},
                },
            },
        )
        assert body["thinking"] == thinking
        assert body["tool_choice"] == (
            {"type": "tool", "name": anthropic.JSON_TOOL_NAME}
            if forced
            else {"type": "auto"}
        )

    @pytest.mark.parametrize(
        "choice",
        ["required", {"type": "function", "function": {"name": "a"}}],
    )
    def test_forced_tool_choice_on_models_that_reject_it(
        self, choice
    ):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "a",
                    "parameters": {"type": "object"},
                },
            }
        ]
        params = {
            "tools": tools,
            "tool_choice": choice,
            "parallel_tool_calls": False,
        }
        turns = [{"role": "user", "content": "Go"}]
        body, _ = anthropic.build_request(
            "claude-sonnet-5-5", turns, params, {}, True
        )
        assert body["tool_choice"] == {
            "type": "auto",
            "disable_parallel_tool_use": True,
        }
        with pytest.raises(
            rh.UnsupportedParamsError, match="claude-opus-5-5"
        ):
            anthropic.build_request(
                "claude-opus-5-5", turns, params, {}, False
            )
        body, _ = anthropic.build_request(
            "claude-fable-5", turns, params, {}, False
        )
        assert body["tool_choice"]["type"] in ("any", "tool")

    def test_messages_url(self):
        assert (
            anthropic.messages_url("https://api.anthropic.com")
            == "https://api.anthropic.com/v1/messages"
        )
        assert (
            anthropic.messages_url("https://proxy.local/v1/")
            == "https://proxy.local/v1/messages"
        )


class TestResponseTranslation:
    def test_text_tool_use_and_thinking(self):
        completion = anthropic.to_chat_completion(
            message_response(
                [
                    {
                        "type": "thinking",
                        "thinking": "Plan.",
                        "signature": "sig",
                    },
                    {"type": "text", "text": "Calling a tool."},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "weather",
                        "input": {"city": "Paris"},
                    },
                ],
                stop_reason="tool_use",
            ),
            "claude-sonnet-4-6",
            False,
        )
        choice = completion.choices[0]
        assert choice.finish_reason == "tool_calls"
        assert choice.message.content == "Calling a tool."
        assert choice.message.tool_calls[0].function.name == "weather"
        assert json.loads(
            choice.message.tool_calls[0].function.arguments
        ) == {"city": "Paris"}
        assert choice.message.reasoning_content == "Plan."
        assert choice.message.thinking_blocks == [
            {
                "type": "thinking",
                "thinking": "Plan.",
                "signature": "sig",
            }
        ]
        assert completion.model_dump()["choices"][0]["message"][
            "thinking_blocks"
        ]

    def test_usage_counts_cache_reads_and_writes_as_prompt_tokens(
        self,
    ):
        completion = anthropic.to_chat_completion(
            message_response(
                [{"type": "text", "text": "OK"}],
                usage={
                    "input_tokens": 10,
                    "output_tokens": 3,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 100,
                },
            ),
            "claude-sonnet-4-6",
            False,
        )
        usage = completion.usage
        assert usage.prompt_tokens == 1010
        assert usage.completion_tokens == 3
        assert usage.total_tokens == 1013
        assert usage.prompt_tokens_details.cached_tokens == 900
        assert usage.cache_creation_input_tokens == 100

    @pytest.mark.parametrize(
        "stop_reason, finish",
        [
            ("end_turn", "stop"),
            ("max_tokens", "length"),
            ("stop_sequence", "stop"),
            ("refusal", "content_filter"),
        ],
    )
    def test_finish_reasons(self, stop_reason, finish):
        completion = anthropic.to_chat_completion(
            message_response(
                [{"type": "text", "text": "x"}],
                stop_reason=stop_reason,
            ),
            "m",
            False,
        )
        assert completion.choices[0].finish_reason == finish

    def test_json_mode_returns_tool_input_as_content(self):
        completion = anthropic.to_chat_completion(
            message_response(
                [
                    {
                        "type": "tool_use",
                        "id": "t",
                        "name": anthropic.JSON_TOOL_NAME,
                        "input": {"a": 1},
                    }
                ],
                stop_reason="tool_use",
            ),
            "m",
            True,
        )
        assert json.loads(completion.choices[0].message.content) == {
            "a": 1
        }
        assert completion.choices[0].message.tool_calls is None
        assert completion.choices[0].finish_reason == "stop"


STREAM_EVENTS = [
    (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_9",
                "model": "claude-sonnet-4-6",
                "usage": {
                    "input_tokens": 20,
                    "cache_read_input_tokens": 5,
                    "output_tokens": 1,
                },
            },
        },
    ),
    (
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
    ),
    (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Hmm."},
        },
    ),
    (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig"},
        },
    ),
    (
        "content_block_stop",
        {"type": "content_block_stop", "index": 0},
    ),
    (
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
    ),
    ("ping", {"type": "ping"}),
    (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "Hel"},
        },
    ),
    (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "lo"},
        },
    ),
    (
        "content_block_stop",
        {"type": "content_block_stop", "index": 1},
    ),
    (
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "tool_use",
                "id": "t1",
                "name": "weather",
                "input": {},
            },
        },
    ),
    (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"city": ',
            },
        },
    ),
    (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '"Paris"}',
            },
        },
    ),
    (
        "content_block_stop",
        {"type": "content_block_stop", "index": 2},
    ),
    (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 42},
        },
    ),
    ("message_stop", {"type": "message_stop"}),
]


def collect(chunks):
    text, reasoning, tool_args, tool_names, finish, usage = (
        "",
        "",
        {},
        {},
        None,
        None,
    )
    for chunk in chunks:
        if chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        text += delta.content or ""
        reasoning += getattr(delta, "reasoning_content", None) or ""
        for call in delta.tool_calls or []:
            if call.function and call.function.name:
                tool_names[call.index] = call.function.name
            tool_args[call.index] = tool_args.get(call.index, "") + (
                (call.function and call.function.arguments) or ""
            )
        finish = choice.finish_reason or finish
    return text, reasoning, tool_names, tool_args, finish, usage


class TestStreamTranslation:
    def test_full_event_sequence(self):
        translator = anthropic.StreamTranslator(
            "claude-sonnet-4-6", include_usage=True, json_mode=False
        )
        chunks = [
            c
            for event, data in STREAM_EVENTS
            for c in translator.handle(event, data)
        ]
        text, reasoning, names, args, finish, usage = collect(chunks)
        assert chunks[0].choices[0].delta.role == "assistant"
        assert chunks[0].id == "msg_9"
        assert text == "Hello"
        assert reasoning == "Hmm."
        assert names == {0: "weather"}
        assert json.loads(args[0]) == {"city": "Paris"}
        assert finish == "tool_calls"
        assert usage.prompt_tokens == 25
        assert usage.completion_tokens == 42
        assert usage.prompt_tokens_details.cached_tokens == 5

    @pytest.mark.parametrize(
        "json_mode,name",
        [(False, "now"), (True, anthropic.JSON_TOOL_NAME)],
    )
    def test_tool_without_arguments_streams_empty_object(
        self, json_mode, name
    ):
        translator = anthropic.StreamTranslator(
            "m", include_usage=False, json_mode=json_mode
        )
        block = {"type": "tool_use", "id": "t1", "name": name}
        events = [
            (
                "content_block_start",
                {"index": 0, "content_block": {**block, "input": {}}},
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": "",
                    },
                },
            ),
            ("content_block_stop", {"index": 0}),
        ]
        chunks = [
            c for e, d in events for c in translator.handle(e, d)
        ]
        text, _, names, args, _, _ = collect(chunks)
        if json_mode:
            assert names == {}
            assert json.loads(text) == {}
        else:
            assert names == {0: "now"}
            assert json.loads(args[0]) == {}

    def test_server_tool_input_is_not_streamed_as_a_tool_call(self):
        translator = anthropic.StreamTranslator(
            "m", include_usage=False, json_mode=False
        )
        events = []
        for index, kind, name, partial in (
            (0, "server_tool_use", "web_search", '{"query": "x"}'),
            (1, "tool_use", "book_trip", '{"city": "Paris"}'),
        ):
            block = {"type": kind, "id": f"b{index}", "name": name}
            delta = {
                "type": "input_json_delta",
                "partial_json": partial,
            }
            events += [
                (
                    "content_block_start",
                    {"index": index, "content_block": block},
                ),
                (
                    "content_block_delta",
                    {"index": index, "delta": delta},
                ),
                ("content_block_stop", {"index": index}),
            ]
        chunks = [
            c for e, d in events for c in translator.handle(e, d)
        ]
        _, _, names, args, _, _ = collect(chunks)
        assert names == {0: "book_trip"}
        assert args == {0: '{"city": "Paris"}'}

    def test_no_usage_chunk_unless_requested(self):
        translator = anthropic.StreamTranslator(
            "m", include_usage=False, json_mode=False
        )
        chunks = [
            c
            for event, data in STREAM_EVENTS
            for c in translator.handle(event, data)
        ]
        assert all(c.choices for c in chunks)

    def test_error_event_raises_mapped_exception(self):
        translator = anthropic.StreamTranslator(
            "m", include_usage=False, json_mode=False
        )
        with pytest.raises(
            rh.ServiceUnavailableError, match="Overloaded"
        ):
            translator.handle(
                "error",
                {
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": "Overloaded",
                    },
                },
            )

    @pytest.mark.parametrize(
        "kind, status",
        [
            ("billing_error", 402),
            ("conflict_error", 409),
            ("timeout_error", 504),
        ],
    )
    def test_error_event_matches_the_http_error(self, kind, status):
        error = {"type": kind, "message": "failed"}
        response = httpx.Response(
            status,
            json={"type": "error", "error": error},
            request=httpx.Request(
                "POST", "https://api.anthropic.com/v1/messages"
            ),
        )
        direct = anthropic.response_error(response, "m")
        streamed = anthropic.stream_error(error, "m")
        assert type(streamed) is type(direct)
        assert streamed.status_code == direct.status_code == status

    def test_sse_parser_handles_comments_and_multiline_data(self):
        lines = [
            ": keepalive",
            "event: a",
            'data: {"x":',
            "data: 1}",
            "",
            "data: {}",
            "",
        ]
        assert list(anthropic.iter_sse(iter(lines))) == [
            ("a", '{"x":\n1}'),
            (None, "{}"),
        ]


def messages(text="Hi"):
    return [{"role": "user", "content": text}]


class TestCompletionThroughAnthropic:
    def test_non_streaming_call(self, mock_http):
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "Hello"}]
                ),
            )
        )
        response = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages(),
            max_tokens=100,
            client=client,
            extra_headers={"anthropic-beta": "x"},
        )
        assert response.choices[0].message.content == "Hello"
        request = recorder.requests[0]
        assert (
            str(request.url)
            == "https://api.anthropic.com/v1/messages"
        )
        assert (
            request.headers["x-api-key"] == "test-anthropic_api_key"
        )
        assert (
            request.headers["anthropic-version"]
            == anthropic.ANTHROPIC_VERSION
        )
        assert request.headers["anthropic-beta"] == "x"
        assert recorder.last_json["model"] == "claude-sonnet-4-6"
        assert recorder.last_json["max_tokens"] == 100

    def test_json_schema_uses_structured_outputs_on_claude_5_5(
        self, mock_http
    ):
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": '{"a": 1}'}]
                ),
            )
        )
        schema = {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": False,
        }
        response = rh.completion(
            model="claude-sonnet-5-5",
            messages=messages(),
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": schema},
            },
            reasoning_effort="high",
            client=client,
        )
        assert json.loads(response.choices[0].message.content) == {
            "a": 1
        }
        sent = recorder.last_json
        assert "tools" not in sent
        assert "tool_choice" not in sent
        assert sent["output_config"] == {
            "format": {"type": "json_schema", "schema": schema},
            "effort": "high",
        }

    def test_provider_prefix_is_stripped(self, mock_http):
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "x"}]
                ),
            )
        )
        rh.completion(
            model="anthropic/claude-sonnet-4-6",
            messages=messages(),
            client=client,
        )
        assert recorder.last_json["model"] == "claude-sonnet-4-6"

    def test_callers_client_supplies_the_key(
        self, mock_http, monkeypatch
    ):
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "Hello"}]
                ),
            )
        )
        client.headers["x-api-key"] = "client-key"
        response = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages(),
            client=client,
        )
        assert response.choices[0].message.content == "Hello"
        assert (
            recorder.requests[0].headers["x-api-key"] == "client-key"
        )

    def test_streaming_call(self, mock_http):
        client, _ = mock_http(
            httpx.Response(
                200,
                content=sse(STREAM_EVENTS),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages(),
            stream=True,
            stream_options={"include_usage": True},
            client=client,
        )
        text, _, names, _, finish, usage = collect(stream)
        assert text == "Hello"
        assert names == {0: "weather"}
        assert finish == "tool_calls"
        assert usage.completion_tokens == 42

    def test_error_status_maps_to_exception(self, mock_http):
        client, _ = mock_http(
            httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "prompt is too long: 300000 tokens",
                    },
                },
            )
        )
        with pytest.raises(rh.ContextWindowExceededError) as raised:
            rh.completion(
                model="claude-sonnet-4-6",
                messages=messages(),
                client=client,
            )
        assert isinstance(raised.value, openai.BadRequestError)
        assert raised.value.status_code == 400
        assert raised.value.llm_provider == "anthropic"
        assert "prompt is too long" in str(raised.value)

    def test_auth_error(self, mock_http):
        client, _ = mock_http(
            httpx.Response(
                401,
                json={
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "invalid x-api-key",
                    },
                },
            )
        )
        with pytest.raises(rh.AuthenticationError):
            rh.completion(
                model="claude-sonnet-4-6",
                messages=messages(),
                client=client,
                num_retries=3,
            )

    def test_retries_rate_limits_then_succeeds(self, mock_http):
        client, recorder = mock_http(
            httpx.Response(
                429,
                json={
                    "type": "error",
                    "error": {
                        "type": "rate_limit_error",
                        "message": "slow down",
                    },
                },
                headers={"retry-after": "1"},
            ),
            httpx.Response(
                529,
                json={
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": "busy",
                    },
                },
            ),
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "Finally"}]
                ),
            ),
        )
        response = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages(),
            client=client,
            num_retries=2,
        )
        assert response.choices[0].message.content == "Finally"
        assert len(recorder.requests) == 3

    def test_retries_exhausted_raises(self, mock_http):
        client, recorder = mock_http(
            httpx.Response(
                529,
                json={
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": "busy",
                    },
                },
            )
        )
        with pytest.raises(rh.ServiceUnavailableError):
            rh.completion(
                model="claude-sonnet-4-6",
                messages=messages(),
                client=client,
                num_retries=1,
            )
        assert len(recorder.requests) == 2

    @pytest.mark.parametrize("library", ["httpx", "httpx2"])
    def test_connection_error_retries_and_maps(self, library):
        lib = pytest.importorskip(library)
        sent = []

        def fail(request):
            sent.append(request)
            raise lib.ConnectError("refused", request=request)

        client = lib.Client(transport=lib.MockTransport(fail))
        with pytest.raises(rh.APIConnectionError):
            rh.completion(
                model="claude-sonnet-4-6",
                messages=messages(),
                client=client,
                num_retries=1,
            )
        assert len(sent) == 2

    async def test_async_streaming_call(self, mock_http):
        client, _ = mock_http(
            httpx.Response(200, content=sse(STREAM_EVENTS)),
            is_async=True,
        )
        stream = await rh.acompletion(
            model="claude-sonnet-4-6",
            messages=messages(),
            stream=True,
            client=client,
        )
        text = ""
        async for chunk in stream:
            if chunk.choices:
                text += chunk.choices[0].delta.content or ""
        assert text == "Hello"

    async def test_async_non_streaming_call(self, mock_http):
        client, _ = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "Async"}]
                ),
            ),
            is_async=True,
        )
        response = await rh.acompletion(
            model="claude-sonnet-4-6",
            messages=messages(),
            client=client,
        )
        assert response.choices[0].message.content == "Async"

    def test_gzip_compresses_the_body_on_every_attempt(
        self, mock_http
    ):
        client, recorder = mock_http(
            httpx.Response(529, json={"error": {"type": "x"}}),
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "Hi"}]
                ),
            ),
        )
        response = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages(),
            gzip=True,
            client=client,
        )
        assert response.choices[0].message.content == "Hi"
        assert len(recorder.requests) == 2
        for request in recorder.requests:
            assert request.headers["content-encoding"] == "gzip"
            body = json.loads(gzip.decompress(request.content))
            assert body["model"] == "claude-sonnet-4-6"

    @pytest.mark.parametrize(
        "env, argument, compressed",
        [
            (None, None, False),
            ("1", None, True),
            ("on", None, True),
            ("0", None, False),
            ("1", False, False),
            (None, True, True),
        ],
    )
    def test_gzip_argument_overrides_routehub_gzip_on(
        self, mock_http, monkeypatch, env, argument, compressed
    ):
        if env is not None:
            monkeypatch.setenv("ROUTEHUB_GZIP_ON", env)
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "x"}]
                ),
            )
        )
        rh.completion(
            model="claude-sonnet-4-6",
            messages=messages(),
            gzip=argument,
            client=client,
        )
        encoding = recorder.requests[0].headers.get(
            "content-encoding"
        )
        assert (encoding == "gzip") is compressed
        assert recorder.last_json["model"] == "claude-sonnet-4-6"

    async def test_async_gzip(self, mock_http):
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [{"type": "text", "text": "Async"}]
                ),
            ),
            is_async=True,
        )
        await rh.acompletion(
            model="claude-sonnet-4-6",
            messages=messages(),
            gzip=True,
            client=client,
        )
        request = recorder.requests[0]
        assert request.headers["content-encoding"] == "gzip"
        assert recorder.last_json["model"] == "claude-sonnet-4-6"


def _text(text, **extra):
    return {"type": "text", "text": text, **extra}


def _thinking(text, signature, **extra):
    return {
        "type": "thinking",
        "thinking": text,
        "signature": signature,
        **extra,
    }


def _redacted(data):
    return {"type": "redacted_thinking", "data": data}


def _tool_use(call_id, name, payload):
    return {
        "type": "tool_use",
        "id": call_id,
        "name": name,
        "input": payload,
    }


def _ev(kind, **body):
    return (kind, {"type": kind, **body})


def _block_events(index, block, *deltas):
    return [
        _ev("content_block_start", index=index, content_block=block),
        *(
            _ev("content_block_delta", index=index, delta=d)
            for d in deltas
        ),
        _ev("content_block_stop", index=index),
    ]


def _dumped_assistant(
    blocks, stop_reason="tool_use", json_mode=False
):
    response = anthropic.to_chat_completion(
        message_response(blocks, stop_reason=stop_reason),
        "claude-sonnet-4-6",
        json_mode,
    )
    return response.model_dump()["choices"][0]["message"]


def _reassemble_stream(chunks):
    """Reassemble an assistant message from Anthropic stream chunks."""
    text, reasoning, thinking, calls, fields = "", "", [], {}, None
    for chunk in chunks:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        text += delta.content or ""
        reasoning += getattr(delta, "reasoning_content", None) or ""
        for item in getattr(delta, "thinking_blocks", None) or []:
            if item.get("type") == "redacted_thinking":
                thinking.append(dict(item))
            elif item.get("signature") is not None and thinking:
                thinking[-1]["signature"] = (
                    thinking[-1].get("signature") or ""
                ) + item["signature"]
            elif (
                thinking
                and thinking[-1].get("type") == "thinking"
                and "signature" not in thinking[-1]
            ):
                thinking[-1]["thinking"] += item.get("thinking", "")
            else:
                thinking.append(dict(item))
        for call in delta.tool_calls or []:
            slot = calls.setdefault(
                call.index,
                {
                    "id": None,
                    "type": "function",
                    "function": {"name": None, "arguments": ""},
                },
            )
            if call.id:
                slot["id"] = call.id
            if call.function and call.function.name:
                slot["function"]["name"] = call.function.name
            if call.function and call.function.arguments:
                slot["function"]["arguments"] += (
                    call.function.arguments
                )
        extra = getattr(delta, "provider_specific_fields", None)
        if extra is not None:
            fields = extra
    message = {"role": "assistant", "content": text or None}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    if thinking:
        message["thinking_blocks"] = thinking
        message["reasoning_content"] = reasoning
    if fields is not None:
        message["provider_specific_fields"] = fields
    return message


CANONICAL_TYPES = [
    "thinking",
    "redacted_thinking",
    "text",
    "tool_use",
    "tool_use",
]

INTERLEAVED_TWO_TOOLS = [
    _thinking("marker A", "opaque-A"),
    _text("part 1"),
    _tool_use("t1", "lookup", {"n": 1}),
    _redacted("opaque-B"),
    _text("part 2"),
    _tool_use("t2", "lookup", {"n": 2}),
]


def _set_fn(key, value):
    return lambda m: m["tool_calls"][0]["function"].__setitem__(
        key, value
    )


def _set_tb(index, key, value):
    return lambda m: m["thinking_blocks"][index].__setitem__(
        key, value
    )


class TestAssistantNativeReplay:
    @pytest.mark.parametrize(
        "blocks, stop_reason",
        [
            pytest.param(
                [
                    _text("part 1"),
                    _thinking("marker A", "opaque-A"),
                    _tool_use(
                        "t1",
                        "lookup",
                        {"z": 1, "a": None, "nested": {"k": "v"}},
                    ),
                    _text("part 2"),
                ],
                "tool_use",
                id="interleaved-one-tool-split-text",
            ),
            pytest.param(
                [
                    _thinking("marker A", "opaque-A"),
                    _text("first"),
                    _tool_use("t1", "lookup", {"item": "A"}),
                    _redacted("opaque-B"),
                    _thinking("marker C", "opaque-C"),
                    _text("second"),
                    _tool_use(
                        "t2", "lookup", {"item": "B", "count": 2}
                    ),
                ],
                "tool_use",
                id="interleaved-two-tools-opaque-and-text",
            ),
            pytest.param(
                [
                    _text("seg A"),
                    _redacted("opaque-A"),
                    _text("seg B"),
                ],
                "end_turn",
                id="split-text-around-opaque-block",
            ),
            pytest.param(
                [_text("seg A"), _text("seg B")],
                "end_turn",
                id="split-text-segments",
            ),
            pytest.param(
                [
                    _thinking("marker A", "opaque-A"),
                    _text("calling"),
                    _tool_use(
                        "t1",
                        "lookup",
                        {"b": [1, True, None], "a": 0},
                    ),
                ],
                "tool_use",
                id="thinking-first-control-with-tool",
            ),
            pytest.param(
                [_thinking("", "opaque-A"), _text("done")],
                "end_turn",
                id="thinking-first-control-empty-thinking",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "replay_mode", ["model_dump", "exclude_none", "message_obj"]
    )
    def test_round_trip_preserves_native_blocks_and_tool_input(
        self, mock_http, blocks, stop_reason, replay_mode
    ):
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    blocks, stop_reason=stop_reason
                ),
            ),
            httpx.Response(200, json=message_response([_text("OK")])),
        )
        first = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages("Start"),
            client=client,
        )
        if replay_mode == "model_dump":
            assistant = first.model_dump()["choices"][0]["message"]
        elif replay_mode == "exclude_none":
            assistant = first.choices[0].message.model_dump(
                exclude_none=True
            )
        else:
            assistant = first.choices[0].message

        tool_ids = [
            b["id"] for b in blocks if b.get("type") == "tool_use"
        ]
        tail = (
            [
                {
                    "role": "tool",
                    "tool_call_id": tid,
                    "content": "result",
                }
                for tid in tool_ids
            ]
            if tool_ids
            else [{"role": "user", "content": "Next"}]
        )
        rh.completion(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Start"}, assistant]
            + tail,
            client=client,
        )
        replayed = recorder.last_json["messages"][1]["content"]
        assert replayed == blocks
        for got, want in zip(replayed, blocks):
            if want.get("type") == "tool_use":
                assert list(got["input"]) == list(want["input"])
                assert json.dumps(got["input"]) == json.dumps(
                    want["input"]
                )

    def _replay(self, assistant):
        body = build(
            [
                {"role": "user", "content": "Start"},
                assistant,
                {"role": "user", "content": "Continue"},
            ]
        )
        return body["messages"][1]["content"]

    def test_message_cache_control_does_not_mutate_saved_blocks(
        self, mock_http
    ):
        original = [
            _text("part 1"),
            _redacted("opaque-A"),
            _text("part 2"),
        ]
        client, recorder = mock_http(
            httpx.Response(200, json=message_response(original)),
            httpx.Response(200, json=message_response([_text("OK")])),
        )
        first = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages("Start"),
            client=client,
        )
        dumped = first.model_dump()["choices"][0]["message"]
        dumped["cache_control"] = CACHE
        rh.completion(
            model="claude-sonnet-4-6",
            messages=[
                {"role": "user", "content": "Start"},
                dumped,
                {"role": "user", "content": "Next"},
            ],
            client=client,
        )
        assert recorder.last_json["messages"][1]["content"] == [
            _text("part 1"),
            _redacted("opaque-A"),
            _text("part 2", cache_control=CACHE),
        ]
        stored = dumped["provider_specific_fields"][
            "anthropic_content_blocks"
        ]
        assert "cache_control" not in stored[-1]

    def test_single_plain_text_omits_native_metadata(self, mock_http):
        completion = anthropic.to_chat_completion(
            message_response([_text("Hello")]),
            "claude-sonnet-4-6",
            False,
        )
        dumped = completion.model_dump()["choices"][0]["message"]
        assert "provider_specific_fields" not in dumped
        assert self._replay(dumped) == [_text("Hello")]

        events = [
            _ev(
                "message_start",
                message={"id": "msg_t", "model": "claude-sonnet-4-6"},
            ),
            *_block_events(
                0,
                {"type": "text", "text": "", "citations": None},
                {"type": "text_delta", "text": "Hello"},
            ),
            _ev("message_delta", delta={"stop_reason": "end_turn"}),
        ]
        client, _ = mock_http(
            httpx.Response(
                200,
                content=sse(events),
                headers={"content-type": "text/event-stream"},
            )
        )
        chunks = list(
            rh.completion(
                model="claude-sonnet-4-6",
                messages=messages("Start"),
                stream=True,
                client=client,
            )
        )
        assert (
            getattr(
                chunks[-1].choices[0].delta,
                "provider_specific_fields",
                None,
            )
            is None
        )

    def test_unsupported_blocks_use_previous_fallback(self):
        dumped = _dumped_assistant(
            [
                _text("seg A"),
                {
                    "type": "server_tool_use",
                    "id": "srv_1",
                    "name": "search",
                    "input": {"q": "marker A"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srv_1",
                    "content": [],
                },
                _text("seg B"),
            ],
            stop_reason="end_turn",
        )
        assert "provider_specific_fields" not in dumped
        assert self._replay(dumped) == [_text("seg Aseg B")]

        injected = {
            "role": "assistant",
            "content": "seg Aseg B",
            "provider_specific_fields": {
                "anthropic_content_blocks": [
                    _text("seg A"),
                    {
                        "type": "server_tool_use",
                        "id": "srv_1",
                        "name": "search",
                        "input": {"q": "marker A"},
                    },
                    _text("seg B"),
                ]
            },
        }
        assert self._replay(injected) == [_text("seg Aseg B")]

        translator = anthropic.StreamTranslator(
            "claude-sonnet-4-6", include_usage=False, json_mode=False
        )
        events = [
            *_block_events(
                0,
                {
                    "type": "server_tool_use",
                    "id": "srv_1",
                    "name": "search",
                    "input": {},
                },
                {
                    "type": "input_json_delta",
                    "partial_json": '{"q": "marker A"}',
                },
            ),
            *_block_events(1, _tool_use("t1", "lookup", {})),
            _ev("message_delta", delta={"stop_reason": "tool_use"}),
        ]
        chunks = [
            c for e, d in events for c in translator.handle(e, d)
        ]
        assert (
            getattr(
                chunks[-1].choices[0].delta,
                "provider_specific_fields",
                None,
            )
            is None
        )

    def test_json_mode_replay_converts_synthetic_tool_to_text(self):
        dumped = _dumped_assistant(
            [
                _thinking("marker A", "opaque-A"),
                _tool_use(
                    "t_json", anthropic.JSON_TOOL_NAME, {"a": 1}
                ),
            ],
            json_mode=True,
        )
        assert "provider_specific_fields" not in dumped
        assert self._replay(dumped) == [
            _thinking("marker A", "opaque-A"),
            _text('{"a":1}'),
        ]

    def test_caller_text_edits_fall_back_to_canonical_rebuild(self):
        edited = _dumped_assistant(INTERLEAVED_TWO_TOOLS)
        edited["content"] = "edited text"
        assert self._replay(edited) == [
            _thinking("marker A", "opaque-A"),
            _redacted("opaque-B"),
            _text("edited text"),
            _tool_use("t1", "lookup", {"n": 1}),
            _tool_use("t2", "lookup", {"n": 2}),
        ]

        cleared = _dumped_assistant(INTERLEAVED_TWO_TOOLS)
        cleared["content"] = None
        assert [b["type"] for b in self._replay(cleared)] == [
            "thinking",
            "redacted_thinking",
            "tool_use",
            "tool_use",
        ]

        structured = _dumped_assistant(INTERLEAVED_TWO_TOOLS)
        structured["content"] = [
            _text("part 1part 2", cache_control=CACHE)
        ]
        assert self._replay(structured)[2] == _text(
            "part 1part 2", cache_control=CACHE
        )

        no_text = _dumped_assistant(
            [
                _tool_use("t1", "lookup", {"n": 1}),
                _redacted("opaque-A"),
            ]
        )
        no_text["content"] = "added"
        assert self._replay(no_text) == [
            _redacted("opaque-A"),
            _text("added"),
            _tool_use("t1", "lookup", {"n": 1}),
        ]

    @pytest.mark.parametrize(
        "mutate, expected_first_input",
        [
            (_set_fn("arguments", '{"n": 99}'), {"n": 99}),
            (_set_fn("arguments", '{"n": true}'), {"n": True}),
            (_set_fn("arguments", '{"n": 1.0}'), {"n": 1.0}),
            (_set_fn("arguments", "not json"), {}),
            (_set_fn("name", "other"), {"n": 1}),
            (
                lambda m: m["tool_calls"][0].__setitem__(
                    "id", "t_new"
                ),
                {"n": 1},
            ),
            (lambda m: m["tool_calls"].pop(), {"n": 1}),
            (lambda m: m["tool_calls"].reverse(), {"n": 2}),
        ],
    )
    def test_caller_tool_edits_fall_back_to_canonical_rebuild(
        self, mutate, expected_first_input
    ):
        dumped = _dumped_assistant(INTERLEAVED_TWO_TOOLS)
        mutate(dumped)
        sent = self._replay(dumped)
        assert [b["type"] for b in sent[:3]] == CANONICAL_TYPES[:3]
        assert sent[2]["text"] == "part 1part 2"
        first_tool = sent[3]
        assert first_tool["type"] == "tool_use"
        assert first_tool["input"] == expected_first_input
        assert json.dumps(first_tool["input"]) == json.dumps(
            expected_first_input
        )

    @pytest.mark.parametrize(
        "mutate, expected_types, check",
        [
            (
                _set_tb(0, "thinking", "marker X"),
                CANONICAL_TYPES,
                lambda s: s[0]["thinking"] == "marker X",
            ),
            (
                _set_tb(0, "signature", "opaque-X"),
                CANONICAL_TYPES,
                lambda s: (
                    s[0]["signature"] == "opaque-X"
                    and s[2]["text"] == "part 1part 2"
                ),
            ),
            (
                _set_tb(1, "data", "opaque-X"),
                CANONICAL_TYPES,
                lambda s: (
                    s[1]["data"] == "opaque-X"
                    and s[2]["text"] == "part 1part 2"
                ),
            ),
            (
                _set_tb(0, "cache_control", CACHE),
                CANONICAL_TYPES,
                lambda s: (
                    s[0]["cache_control"] == CACHE
                    and s[2]["text"] == "part 1part 2"
                ),
            ),
            (
                lambda m: m.pop("thinking_blocks"),
                ["text", "tool_use", "tool_use"],
                lambda s: s[0]["text"] == "part 1part 2",
            ),
            (
                lambda m: m.__setitem__(
                    "reasoning_content", "edited"
                ),
                CANONICAL_TYPES,
                lambda s: s[2]["text"] == "part 1part 2",
            ),
            (
                lambda m: m["provider_specific_fields"][
                    "anthropic_content_blocks"
                ][1].__setitem__("text", "tampered"),
                CANONICAL_TYPES,
                lambda s: s[2]["text"] == "part 1part 2",
            ),
            (
                lambda m: m.__setitem__(
                    "provider_specific_fields",
                    {"anthropic_content_blocks": "invalid"},
                ),
                CANONICAL_TYPES,
                lambda s: s[2]["text"] == "part 1part 2",
            ),
        ],
    )
    def test_caller_opaque_block_edits_fall_back_to_canonical(
        self, mutate, expected_types, check
    ):
        dumped = _dumped_assistant(INTERLEAVED_TWO_TOOLS)
        mutate(dumped)
        sent = self._replay(dumped)
        assert [b["type"] for b in sent] == expected_types
        assert check(sent)

    def test_hand_constructed_messages_use_canonical_rebuild(self):
        manual = {
            "role": "assistant",
            "content": "hello",
            "thinking_blocks": [_thinking("marker A", "opaque-A")],
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"x": 1}',
                    },
                }
            ],
            "provider_specific_fields": {
                "other_provider": {"opaque": "label"}
            },
        }
        assert self._replay(manual) == [
            _thinking("marker A", "opaque-A"),
            _text("hello"),
            _tool_use("t1", "lookup", {"x": 1}),
        ]

    def test_streaming_final_chunk_preserves_interleaved_replay(
        self, mock_http
    ):
        events = [
            _ev(
                "message_start",
                message={
                    "id": "msg_stream_1",
                    "model": "claude-sonnet-4-6",
                    "usage": {"input_tokens": 12, "output_tokens": 1},
                },
            ),
            *_block_events(
                0,
                {"type": "thinking", "thinking": ""},
                {"type": "thinking_delta", "thinking": "marker A"},
                {"type": "signature_delta", "signature": "opaque-A"},
            ),
            *_block_events(
                1, _text(""), {"type": "text_delta", "text": "part 1"}
            ),
            *_block_events(
                2,
                _tool_use("t1", "lookup", {}),
                {
                    "type": "input_json_delta",
                    "partial_json": '{"item": ',
                },
                {"type": "input_json_delta", "partial_json": '"A"}'},
            ),
            *_block_events(3, _redacted("opaque-B")),
            *_block_events(
                4, _text(""), {"type": "text_delta", "text": "part 2"}
            ),
            *_block_events(5, _tool_use("t2", "ping", {})),
            _ev(
                "message_delta",
                delta={"stop_reason": "tool_use"},
                usage={"output_tokens": 30},
            ),
            _ev("message_stop"),
        ]
        expected = [
            _thinking("marker A", "opaque-A"),
            _text("part 1"),
            _tool_use("t1", "lookup", {"item": "A"}),
            _redacted("opaque-B"),
            _text("part 2"),
            _tool_use("t2", "ping", {}),
        ]
        client, recorder = mock_http(
            httpx.Response(
                200,
                content=sse(events),
                headers={"content-type": "text/event-stream"},
            ),
            httpx.Response(
                200, json=message_response([_text("Done")])
            ),
        )
        chunks = list(
            rh.completion(
                model="claude-sonnet-4-6",
                messages=messages("Start"),
                stream=True,
                stream_options={"include_usage": True},
                client=client,
            )
        )
        assert chunks[-1].choices == []
        assert chunks[-1].usage.completion_tokens == 30
        closing = chunks[-2]
        assert closing.choices[0].finish_reason == "tool_calls"
        assert (
            closing.choices[0].delta.provider_specific_fields[
                "anthropic_content_blocks"
            ]
            == expected
        )

        rh.completion(
            model="claude-sonnet-4-6",
            messages=[
                {"role": "user", "content": "Start"},
                _reassemble_stream(chunks),
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "content": "r1",
                },
                {
                    "role": "tool",
                    "tool_call_id": "t2",
                    "content": "r2",
                },
            ],
            client=client,
        )
        assert (
            recorder.last_json["messages"][1]["content"] == expected
        )

    def test_streaming_malformed_tool_json_omits_native_metadata(
        self,
    ):
        translator = anthropic.StreamTranslator(
            "claude-sonnet-4-6", include_usage=False, json_mode=False
        )
        events = [
            *_block_events(
                0,
                _tool_use("t1", "lookup", {}),
                {
                    "type": "input_json_delta",
                    "partial_json": '{"broken":',
                },
            ),
            _ev("message_delta", delta={"stop_reason": "tool_use"}),
        ]
        chunks = [
            c for e, d in events for c in translator.handle(e, d)
        ]
        assert chunks[-1].choices[0].finish_reason == "tool_calls"
        assert (
            getattr(
                chunks[-1].choices[0].delta,
                "provider_specific_fields",
                None,
            )
            is None
        )

    @pytest.mark.parametrize(
        "text_block, extra_delta",
        [
            (
                {"type": "text", "text": "", "citations": None},
                {
                    "type": "citations_delta",
                    "citation": {"type": "marker"},
                },
            ),
            (
                {
                    "type": "text",
                    "text": "",
                    "citations": "not-a-list",
                },
                {
                    "type": "citations_delta",
                    "citation": {"type": "marker"},
                },
            ),
            (
                _text(""),
                {"type": "unknown_delta", "value": "marker"},
            ),
        ],
    )
    def test_streaming_unhandled_delta_invalidates_native_metadata(
        self, text_block, extra_delta
    ):
        translator = anthropic.StreamTranslator(
            "claude-sonnet-4-6", include_usage=False, json_mode=False
        )
        events = [
            *_block_events(
                0,
                {"type": "thinking", "thinking": ""},
                {"type": "thinking_delta", "thinking": "marker A"},
                {"type": "signature_delta", "signature": "opaque-A"},
            ),
            *_block_events(
                1,
                text_block,
                {"type": "text_delta", "text": "part 1"},
                extra_delta,
            ),
            _ev("message_delta", delta={"stop_reason": "end_turn"}),
        ]
        chunks = [
            c for e, d in events for c in translator.handle(e, d)
        ]
        text, reasoning, _, _, finish, _ = collect(chunks)
        assert text == "part 1"
        assert reasoning == "marker A"
        assert finish == "stop"
        assert (
            getattr(
                chunks[-1].choices[0].delta,
                "provider_specific_fields",
                None,
            )
            is None
        )

    @pytest.mark.parametrize(
        "target_model",
        [
            "gpt-5.4-mini",
            "deepseek/deepseek-chat",
            "openrouter/anthropic/claude-sonnet-4.6",
        ],
    )
    def test_native_metadata_is_stripped_for_other_providers(
        self, mock_http, mock_openai, target_model
    ):
        stream_events = [
            _ev(
                "message_start",
                message={"id": "msg_s", "model": "claude-sonnet-4-6"},
            ),
            *_block_events(
                0,
                {"type": "thinking", "thinking": ""},
                {"type": "thinking_delta", "thinking": "marker A"},
                {"type": "signature_delta", "signature": "opaque-A"},
            ),
            *_block_events(
                1, _text(""), {"type": "text_delta", "text": "part 1"}
            ),
            *_block_events(2, _redacted("opaque-B")),
            *_block_events(
                3, _text(""), {"type": "text_delta", "text": "part 2"}
            ),
            _ev("message_delta", delta={"stop_reason": "end_turn"}),
        ]
        claude, _ = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    [
                        _thinking("marker A", "opaque-A"),
                        _text("part 1"),
                        _redacted("opaque-B"),
                        _text("part 2"),
                    ]
                ),
            ),
            httpx.Response(
                200,
                content=sse(stream_events),
                headers={"content-type": "text/event-stream"},
            ),
        )
        first = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages("Start"),
            client=claude,
        )
        dumped = first.model_dump()["choices"][0]["message"]
        streamed = _reassemble_stream(
            list(
                rh.completion(
                    model="claude-sonnet-4-6",
                    messages=messages("Start"),
                    stream=True,
                    client=claude,
                )
            )
        )
        assert "provider_specific_fields" in dumped
        assert "provider_specific_fields" in streamed

        other, recorder = mock_openai(
            httpx.Response(200, json=chat_completion("OK")),
        )
        for assistant in (
            first.choices[0].message,
            dumped,
            streamed,
        ):
            rh.completion(
                model=target_model,
                messages=[
                    {"role": "user", "content": "Start"},
                    assistant,
                    {"role": "user", "content": "Continue"},
                ],
                client=other,
                api_key="test-key",
            )
            sent = recorder.last_json["messages"][1]
            assert "provider_specific_fields" not in sent
            assert "thinking_blocks" not in sent
            assert "reasoning_content" not in sent
            assert sent["content"] == "part 1part 2"

        assert "provider_specific_fields" in dumped
        assert "provider_specific_fields" in streamed

    @pytest.mark.parametrize("bad_type", [[], {"nested": 1}, 123])
    def test_unhashable_or_non_string_block_type_falls_back_safely(
        self, bad_type
    ):
        malformed = {
            "role": "assistant",
            "content": "hello",
            "thinking_blocks": [_thinking("marker A", "opaque-A")],
            "provider_specific_fields": {
                "anthropic_content_blocks": [
                    {"type": bad_type},
                    _text("hello"),
                ]
            },
        }
        assert self._replay(malformed) == [
            _thinking("marker A", "opaque-A"),
            _text("hello"),
        ]

        translator = anthropic.StreamTranslator(
            "claude-sonnet-4-6", include_usage=False, json_mode=False
        )
        events = [
            *_block_events(
                0,
                {"type": "thinking", "thinking": ""},
                {"type": "thinking_delta", "thinking": "marker A"},
                {"type": "signature_delta", "signature": "opaque-A"},
            ),
            *_block_events(1, {"type": bad_type}),
            *_block_events(
                2, _text(""), {"type": "text_delta", "text": "hello"}
            ),
            _ev("message_delta", delta={"stop_reason": "end_turn"}),
        ]
        chunks = [
            c for e, d in events for c in translator.handle(e, d)
        ]
        text, reasoning, _, _, finish, _ = collect(chunks)
        assert (text, reasoning, finish) == (
            "hello",
            "marker A",
            "stop",
        )
        assert (
            getattr(
                chunks[-1].choices[0].delta,
                "provider_specific_fields",
                None,
            )
            is None
        )

    def _interleaved_tool_case(self):
        blocks = [
            _text("lead text"),
            _thinking("marker A", "opaque-A"),
            _text("\nbetween text\n"),
            _tool_use("t1", "lookup", {"item": "A"}),
            _thinking("marker B", "opaque-B"),
        ]
        fallback = [
            _thinking("marker A", "opaque-A"),
            _thinking("marker B", "opaque-B"),
            _text("edited"),
            _tool_use("t1", "lookup", {"item": "A"}),
        ]
        tool_turn = {
            "role": "tool",
            "tool_call_id": "t1",
            "content": "result",
        }
        return blocks, fallback, tool_turn

    def test_sync_interleaved_tool_round_trip_and_fallback(
        self, mock_http
    ):
        blocks, fallback, tool_turn = self._interleaved_tool_case()
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(blocks, stop_reason="tool_use"),
            ),
            httpx.Response(200, json=message_response([_text("OK")])),
        )
        first = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages("Start"),
            client=client,
        )
        dumped = first.model_dump()["choices"][0]["message"]
        assert dumped["content"] == "lead text\nbetween text\n"
        for assistant, expected in (
            (dumped, blocks),
            ({**dumped, "content": "edited"}, fallback),
        ):
            rh.completion(
                model="claude-sonnet-4-6",
                messages=[
                    {"role": "user", "content": "Start"},
                    assistant,
                    tool_turn,
                ],
                client=client,
            )
            assert (
                recorder.last_json["messages"][1]["content"]
                == expected
            )

    async def test_async_interleaved_tool_round_trip_and_fallback(
        self, mock_http
    ):
        blocks, fallback, tool_turn = self._interleaved_tool_case()
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(blocks, stop_reason="tool_use"),
            ),
            httpx.Response(200, json=message_response([_text("OK")])),
            is_async=True,
        )
        first = await rh.acompletion(
            model="claude-sonnet-4-6",
            messages=messages("Start"),
            client=client,
        )
        dumped = first.model_dump()["choices"][0]["message"]
        assert dumped["content"] == "lead text\nbetween text\n"
        for assistant, expected in (
            (dumped, blocks),
            ({**dumped, "content": "edited"}, fallback),
        ):
            await rh.acompletion(
                model="claude-sonnet-4-6",
                messages=[
                    {"role": "user", "content": "Start"},
                    assistant,
                    tool_turn,
                ],
                client=client,
            )
            assert (
                recorder.last_json["messages"][1]["content"]
                == expected
            )

    def test_whitespace_only_text_blocks_use_safe_fallback(
        self, mock_http
    ):
        lead_blocks = [
            _text("lead text"),
            _thinking("marker A", "opaque-A"),
            _text("\n\n"),
            _tool_use("t1", "lookup", {"item": "A"}),
            _thinking("marker B", "opaque-B"),
        ]
        only_ws_blocks = [
            _thinking("marker A", "opaque-A"),
            _text("\n\n"),
            _tool_use("t1", "lookup", {"item": "A"}),
        ]
        tool_turn = {
            "role": "tool",
            "tool_call_id": "t1",
            "content": "result",
        }
        client, recorder = mock_http(
            httpx.Response(
                200,
                json=message_response(
                    lead_blocks, stop_reason="tool_use"
                ),
            ),
            httpx.Response(200, json=message_response([_text("OK")])),
            httpx.Response(
                200,
                json=message_response(
                    only_ws_blocks, stop_reason="tool_use"
                ),
            ),
            httpx.Response(200, json=message_response([_text("OK")])),
        )

        lead_msg = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages("Start"),
            client=client,
        ).model_dump()["choices"][0]["message"]
        assert lead_msg["content"] == "lead text\n\n"
        assert "provider_specific_fields" not in lead_msg
        rh.completion(
            model="claude-sonnet-4-6",
            messages=[
                {"role": "user", "content": "Start"},
                lead_msg,
                tool_turn,
            ],
            client=client,
        )
        assert recorder.last_json["messages"][1]["content"] == [
            _thinking("marker A", "opaque-A"),
            _thinking("marker B", "opaque-B"),
            _text("lead text\n\n"),
            _tool_use("t1", "lookup", {"item": "A"}),
        ]

        ws_msg = rh.completion(
            model="claude-sonnet-4-6",
            messages=messages("Start"),
            client=client,
        ).model_dump()["choices"][0]["message"]
        assert ws_msg["content"] == "\n\n"
        assert "provider_specific_fields" not in ws_msg
        rh.completion(
            model="claude-sonnet-4-6",
            messages=[
                {"role": "user", "content": "Start"},
                ws_msg,
                tool_turn,
            ],
            client=client,
        )
        assert recorder.last_json["messages"][1]["content"] == [
            _thinking("marker A", "opaque-A"),
            _tool_use("t1", "lookup", {"item": "A"}),
        ]

        saved_ws = {
            **lead_msg,
            "provider_specific_fields": {
                "anthropic_content_blocks": lead_blocks
            },
        }
        assert self._replay(saved_ws) == [
            _thinking("marker A", "opaque-A"),
            _thinking("marker B", "opaque-B"),
            _text("lead text\n\n"),
            _tool_use("t1", "lookup", {"item": "A"}),
        ]
        saved_only_ws = {
            **ws_msg,
            "provider_specific_fields": {
                "anthropic_content_blocks": only_ws_blocks
            },
        }
        assert self._replay(saved_only_ws) == [
            _thinking("marker A", "opaque-A"),
            _tool_use("t1", "lookup", {"item": "A"}),
        ]

        translator = anthropic.StreamTranslator(
            "claude-sonnet-4-6", include_usage=False, json_mode=False
        )
        events = [
            *_block_events(
                0,
                {"type": "thinking", "thinking": ""},
                {"type": "thinking_delta", "thinking": "marker A"},
                {"type": "signature_delta", "signature": "opaque-A"},
            ),
            *_block_events(
                1, _text(""), {"type": "text_delta", "text": "\n\n"}
            ),
            *_block_events(2, _tool_use("t1", "lookup", {})),
            _ev("message_delta", delta={"stop_reason": "tool_use"}),
        ]
        chunks = [
            c for e, d in events for c in translator.handle(e, d)
        ]
        text, reasoning, names, _, finish, _ = collect(chunks)
        assert (text, reasoning, names, finish) == (
            "\n\n",
            "marker A",
            {0: "lookup"},
            "tool_calls",
        )
        assert (
            getattr(
                chunks[-1].choices[0].delta,
                "provider_specific_fields",
                None,
            )
            is None
        )

    def test_tool_arguments_match_guards_string_reserialization_error(
        self, monkeypatch
    ):
        real_dumps = anthropic.dumps_str
        calls = 0

        def flaky_dumps(value):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("cannot serialize")
            return real_dumps(value)

        monkeypatch.setattr(anthropic, "dumps_str", flaky_dumps)
        assert (
            anthropic._tool_arguments_match('{"a": 1}', {"a": 1})
            is False
        )
