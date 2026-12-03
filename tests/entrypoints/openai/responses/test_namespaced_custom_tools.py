# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration-style tests for #69459: namespaced grammar custom tools.

Covers: function-shim construction, output conversion (custom_tool_call with
namespace + input), and name resolution. Pure-frontend; no engine needed.
"""

from __future__ import annotations

import pytest
from openai.types.responses import NamespaceTool

from vllm.entrypoints.openai.responses.utils import (
    build_response_output_items,
    custom_tool_names,
)
from vllm.tool_parsers.utils import (
    FunctionCall,
    build_responses_tool_call_name_map,
    flat_namespace_tool_name,
    get_function_tools,
)


def _grammar_exec(name: str = "exec") -> dict:
    return {
        "type": "custom",
        "name": name,
        "description": "Run a shell command.",
        "format": {
            "type": "grammar",
            "syntax": "lark",
            "definition": 'start: "ls" | "pwd"',
        },
    }


def _functions_namespace() -> NamespaceTool:
    return NamespaceTool.model_validate(
        {
            "type": "namespace",
            "name": "functions",
            "description": "Codex functions namespace",
            "tools": [
                {
                    "type": "function",
                    "name": "fs_read",
                    "description": "read",
                    "parameters": {"type": "object", "properties": {}},
                },
                _grammar_exec(),
            ],
        }
    )


def test_function_tools_keep_namespaced_custom_tool() -> None:
    out = get_function_tools([_functions_namespace()])
    by_name = {t.name: t for t in out}
    assert "functions__fs_read" in by_name
    assert "functions__exec" in by_name
    exec_shim = by_name["functions__exec"]
    assert exec_shim.parameters is not None
    props = exec_shim.parameters.get("properties", {})
    assert "input" in props, "shim must keep the freeform input argument"


def test_custom_tool_names_include_namespace() -> None:
    names = custom_tool_names([_functions_namespace()])
    assert names == frozenset({"functions__exec"})


def test_name_map_resolves_namespaced_custom() -> None:
    name_map = build_responses_tool_call_name_map([_functions_namespace()])
    resolved = name_map.get("functions__exec")
    assert resolved is not None
    assert resolved.name == "exec"
    assert resolved.namespace == "functions"


def test_output_reports_custom_tool_call_with_namespace() -> None:
    tools = [_functions_namespace()]
    call = FunctionCall(
        id="call_1",
        name=flat_namespace_tool_name("functions", "exec"),
        arguments='{"input": "ls -la"}',
    )
    items = build_response_output_items(
        reasoning=None,
        content=None,
        tool_calls=[call],
        tools=tools,
        finish_reason="stop",
    )
    custom_calls = [i for i in items if i.type == "custom_tool_call"]
    assert len(custom_calls) == 1
    ctc = custom_calls[0]
    assert ctc.name == "exec"
    assert getattr(ctc, "namespace", None) == "functions"
    assert ctc.input == "ls -la"


def test_plain_function_call_unaffected() -> None:
    tools = [_functions_namespace()]
    call = FunctionCall(
        id="call_2",
        name=flat_namespace_tool_name("functions", "fs_read"),
        arguments='{"path": "a.py"}',
    )
    items = build_response_output_items(
        reasoning=None,
        content=None,
        tool_calls=[call],
        tools=tools,
        finish_reason="stop",
    )
    fn_calls = [i for i in items if i.type == "function_call"]
    assert len(fn_calls) == 1
    assert fn_calls[0].name == "fs_read"
    assert getattr(fn_calls[0], "namespace", None) == "functions"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
