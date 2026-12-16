import ast
import asyncio
import csv
import inspect
import logging
import re
import typing
import warnings
import weakref
from copy import deepcopy
from inspect import Parameter
from io import StringIO
from typing import Any

from pydantic import ConfigDict, Field, create_model
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import PydanticOmit

from agentlys.model import Message


# Reads back the size a previous cut reported, so a second cut can still name
# what the tool actually produced.
_MARKER_ORIGINAL_RE = re.compile(r"\n\[truncated: \d+ of (\d+) characters shown,")
_MARKER_TAIL_CHARS = 300

NARROW_THE_CALL = (
    " Narrow the call (filters, limit, pagination) — retrying it unchanged"
    " returns the same cut."
)


def truncate_with_marker(
    text: str,
    limit: typing.Optional[int],
    *,
    label: str = "",
    advice: str = NARROW_THE_CALL,
    full_length: typing.Optional[int] = None,
) -> str:
    """Cut ``text`` to ``limit`` and tell the model what it lost.

    The marker is the model's only signal that a result is incomplete. It says
    how much is missing and what to do about it, because retrying the same call
    returns the same cut.

    When ``text`` already carries a marker — an MCP result capped by its own
    server budget before the chat loop sees it — the size reported is the one
    that marker names, not the length of the intermediate string. Otherwise a
    500 000-character result capped twice would be announced as 100 000, which
    is a confident lie about how much the model is missing.

    ``full_length`` is for a caller that only built the beginning of a longer
    text: ``text`` is that beginning, ``full_length`` the size of all of it.
    """
    if limit is None or len(text) <= limit:
        return text
    total = len(text)
    already_cut = _MARKER_ORIGINAL_RE.search(text[-_MARKER_TAIL_CHARS:])
    if already_cut:
        total = max(total, int(already_cut.group(1)))
    if full_length is not None:
        total = full_length
    dropped_pct = round(100 * (total - limit) / total)
    logging.warning(
        "Tool output truncated from %d to %d characters%s",
        total,
        limit,
        f" ({label})" if label else "",
    )
    return (
        text[:limit]
        + f"\n[truncated: {limit} of {total} characters shown, {dropped_pct}% dropped."
        + advice
        + "]"
    )


def limit_data_size(
    data: list[dict[str, str]], character_limit: int = 10000
) -> list[dict[str, str]]:
    """Keep whole rows within the key/value budget, clipping only a lone first row."""
    remaining = character_limit
    result = []
    for row in data:
        remaining -= sum(len(str(k)) + len(str(v)) for k, v in row.items())
        remaining -= max(0, len(row) - 1)  # separators
        if remaining >= 0:
            result.append(row)
            continue
        if result:
            break
        if len(row) > character_limit:
            raise ValueError(
                "Too many fields to display data within the character limit."
            )
        per_field = character_limit // len(row)
        return [{k: str(v)[:per_field] for k, v in row.items()}]
    return result


def _dump_rows_csv(rows: list[dict], character_limit: int | None = None) -> str | None:
    # Keep columns in first-seen order across heterogeneous query results.
    header = dict.fromkeys(key for row in rows for key in row)
    # With disjoint keys, padding every row to the union of columns can take
    # quadratic space. Skip this prefix if the commas alone exceed the budget.
    if character_limit and (len(header) - 1) * (len(rows) + 1) > character_limit:
        return None
    with StringIO() as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(map(row.get, header) for row in rows)
        value = output.getvalue().strip()
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    if character_limit and len(value) > character_limit:
        return None
    return value


def csv_dumps(data: list[dict], character_limit: typing.Optional[int] = None) -> str:
    # Dumps to CSV, with header row
    if not data:
        return "[]"

    if character_limit:
        try:
            limited_data = limit_data_size(data, character_limit=character_limit)
        except ValueError as e:
            return f"Error: {e}"
    else:
        limited_data = data

    # Recompute the header after each cut, since later rows may add columns.
    while (output := _dump_rows_csv(limited_data, character_limit)) is None:
        if len(limited_data) <= 1:
            return "Error: Too many fields to display data within the character limit."
        limited_data = limited_data[: len(limited_data) // 2]

    csv_content = f"```csv\n{output}\n```"

    if len(limited_data) < len(data):
        csv_content += f"\n\n... {len(limited_data)} of {len(data)} rows displayed."
    return csv_content


def parse_function(text: str) -> dict:
    # Cleaning the text
    lines = text.strip().split("\n")
    text = " ".join(
        line[2:] if line.startswith(">") else line for line in lines
    )  # remove the leading ">"

    # Replacing the multiline string delimiters
    parts = text.split("```")
    for i in range(1, len(parts), 2):
        parts[i] = f"'''{parts[i]}'''"
    text = "".join(parts)

    # Parsing the text using ast
    parsed = ast.parse(text).body[0].value

    # Check if it's a valid function call
    if not isinstance(parsed, ast.Call):
        raise ValueError("The text does not contain a valid function call.")

    # Extracting the function name
    function_name = parsed.func.id

    # Extracting the arguments
    arguments = {}
    for keyword in parsed.keywords:
        value = keyword.value
        if isinstance(value, ast.Constant):
            arguments[keyword.arg] = value.value
        elif isinstance(value, ast.List):
            arguments[keyword.arg] = [
                el.value for el in value.elts if isinstance(el, ast.Constant)
            ]
        elif isinstance(value, ast.Dict):
            arguments[keyword.arg] = {
                k.value: v.value
                for k, v in zip(value.keys, value.values)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)
            }

    if not arguments:
        raise ValueError("The function call does not contain any arguments.")

    return {"name": function_name, "arguments": arguments}


def split_message(message):
    """Split message into content and function_call_str
    > message = "boat > flight\n> attack()"
    > split_message(message)
    > ('boat > flight', 'attack()')
    """
    lines = message.split("\n")
    content = []
    function_call_str = []

    switch = False
    for line in lines:
        if line.startswith(">"):
            switch = True
            function_call_str.append(line[1:].strip())  # Remove the leading ">"
        else:
            if switch:
                function_call_str.append(line)
            else:
                content.append(line)

    return "\n".join(content), "\n".join(function_call_str)


def parse_chat_template(filename) -> list[Message]:
    with open(filename) as f:
        string = f.read()

    # split the string by "\n## " to get a list of speaker and message pairs
    # Prepend \n so the first "## " at the start of the file is also matched.
    # Using "\n## " (not "## ") avoids splitting on "### " subsection headings
    # which contain "## " as a substring.
    pairs = ("\n" + string).split("\n## ")[1:]

    # split each element of the resulting list by "\n" to separate the speaker and message
    pairs = [pair.split("\n", 1) for pair in pairs]

    # create a list of tuples
    examples_pairs_str = [(pair[0], pair[1].strip()) for pair in pairs]

    parsed_examples = []
    instruction = None
    for ind, example in enumerate(examples_pairs_str):
        # If first message role is a system message, extract the example
        if ind == 0 and example[0] == "system":
            instruction = example[1]
        else:
            role = example[0].strip().lower()
            message = example[1]

            content, function_call_str = split_message(message)
            if function_call_str:
                parsed_examples.append(
                    {
                        "role": role,
                        "content": content if content else None,
                        "function_call": {**parse_function(function_call_str)},
                    }
                )
            else:
                parsed_examples.append(
                    {
                        "role": role,
                        "content": message,
                    }
                )

    examples: list[Message] = []
    for ind, example in enumerate(parsed_examples):
        # Herit name from message role
        function_call_id = None
        if "function_call" in example:
            function_call_id = "example_" + str(ind)
        if example["role"] == "function":
            function_call_id = "example_" + str(ind - 1)

        message = Message(
            **example,
            name="example_" + example["role"],
            id="example_" + str(ind),
            function_call_id=function_call_id,
        )
        examples.append(message)

    return instruction, examples


# Replace the old class with a ConfigDict
AllowNonTypedParamsConfig = ConfigDict(
    arbitrary_types_allowed=True,
    # Function arguments are ultimately expanded as ``func(**arguments)``.
    # Close the root object so providers know that invented keyword arguments
    # are invalid instead of letting them reach Python as a TypeError.
    extra="forbid",
)


class OmitClassJsonSchema(GenerateJsonSchema):
    def handle_invalid_for_json_schema(self, schema, error_info: str):
        raise PydanticOmit


# Google-style Args entry: `name: description` or `name (type): description`
_ARGS_PARAM_RE = re.compile(r"^(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")

# Section headers that end the Args block when they appear where a new
# parameter entry would be expected.
_DOCSTRING_SECTIONS = frozenset(
    [
        "returns",
        "return",
        "raises",
        "yields",
        "yield",
        "examples",
        "example",
        "note",
        "notes",
        "attributes",
    ]
)


def _parse_docstring(func_name, docstring, signature_params):
    """Extract (description, param_descriptions) from a Google-style docstring.

    The Args block is parsed indentation-aware: a line indented deeper than
    the parameter entry it follows is accumulated into that parameter's
    description. `(type)` suffixes are stripped from parameter names, and
    names are validated against the function signature — a documented
    parameter missing from the signature (or an unattributable line) emits
    a warning instead of silently corrupting the schema.
    """
    description_lines = []
    param_descriptions = {}
    in_args = False
    current_param = None  # parameter whose description is being accumulated
    current_indent = 0

    for raw_line in inspect.cleandoc(docstring).split("\n"):
        line = raw_line.strip()
        if not in_args:
            if line.lower().startswith("args:"):
                in_args = True
            elif line:  # Only add non-empty lines to description
                description_lines.append(line)
            continue

        if not line:
            break
        indent = len(raw_line) - len(raw_line.lstrip())
        if current_param is not None and indent > current_indent:
            # Indented continuation line of the current parameter entry
            if current_param in param_descriptions:
                param_descriptions[current_param] = (
                    param_descriptions[current_param] + " " + line
                ).strip()
            continue

        match = _ARGS_PARAM_RE.match(line)
        if match:
            param_name, param_desc = match.groups()
            lookup_name = param_name.lstrip("*")
            if lookup_name in signature_params:
                current_param = lookup_name
                current_indent = indent
                param_descriptions[lookup_name] = param_desc.strip()
                continue
            if param_name.lower() in _DOCSTRING_SECTIONS:
                break  # End of the Args block (Returns:, Raises:, ...)
            warnings.warn(
                f"Docstring of `{func_name}` documents parameter "
                f"'{param_name}' which is not in the function signature; "
                "it is ignored.",
                stacklevel=3,
            )
            # Consume its continuation lines without attributing them
            current_param = param_name
            current_indent = indent
        else:
            warnings.warn(
                f"Docstring of `{func_name}`: cannot attribute line "
                f"{line!r} in the Args block to a parameter; it is ignored.",
                stacklevel=3,
            )
            # Lines indented under an unattributable line (eg an unknown
            # subsection) must not leak into the previous parameter either
            current_param = None

    description = " ".join(description_lines) if description_lines else None
    return description, param_descriptions


# Building a Pydantic model dominates repeated tool registration. Key by the
# underlying function so the cache never holds a bound method (or its owner).
_parameter_schemas = weakref.WeakKeyDictionary()


def _build_parameters(name, params, descriptions):
    fields = {}
    for param in params:
        annotation = Any if param.annotation is Parameter.empty else param.annotation
        default = ... if param.default is Parameter.empty else param.default
        if param.name in descriptions:
            default = Field(default=default, description=descriptions[param.name])
        fields[param.name] = (annotation, default)

    return create_model(
        f"Input for `{name}`", __config__=AllowNonTypedParamsConfig, **fields
    ).model_json_schema(mode="validation", schema_generator=OmitClassJsonSchema)


def _parameter_schema(f, params, descriptions):
    target = getattr(f, "__func__", f)
    # Mutable defaults can change in place without changing the signature.
    if not inspect.isfunction(target) or any(
        p.default is not Parameter.empty
        and type(p.default) not in (str, int, float, bool, type(None))
        for p in params
    ):
        return _build_parameters(f.__name__, params, descriptions)

    cached = _parameter_schemas.get(target)
    if cached is not None:
        name, previous, docs, schema = cached
        if (
            name == f.__name__
            and docs == descriptions
            and len(previous) == len(params)
            and all(
                a.name == b.name
                and a.annotation is b.annotation
                and a.default is b.default
                for a, b in zip(previous, params)
            )
        ):
            return deepcopy(schema)

    schema = _build_parameters(f.__name__, params, descriptions)
    _parameter_schemas[target] = (f.__name__, params, descriptions, schema)
    return deepcopy(schema)


def inspect_schema(f):
    signature = inspect.signature(f)
    description, descriptions = _parse_docstring(
        f.__name__, f.__doc__ or "", set(signature.parameters)
    )
    params = tuple(
        p
        for p in signature.parameters.values()
        if p.name not in ("self", "from_response")
    )
    return {
        "name": f.__name__,
        "description": description,
        "parameters": _parameter_schema(f, params, descriptions),
    }


def get_event_loop_or_create():
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        pass
    try:
        return asyncio.get_event_loop()
    except RuntimeError:
        # No current event loop in this thread (get_event_loop raises on
        # non-main threads, and on every thread from Python 3.14 on)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop
