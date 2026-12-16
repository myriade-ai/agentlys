import unittest
import warnings

from pydantic import BaseModel

from agentlys.model import Message
from agentlys.utils import csv_dumps, inspect_schema, limit_data_size, parse_function


class TestLimitDataSizeUpdated(unittest.TestCase):
    def setUp(self):
        self.test_data_1 = [
            {"name": "Alice", "age": "25", "city": "New York"},
            {"name": "Bob", "age": "30", "city": "San Francisco"},
            {"name": "Charlie", "age": "35", "city": "Los Angeles"},
            {"name": "Daisy", "age": "40", "city": "Houston"},
        ]

        self.test_data_2 = [
            {"name": "Alice", "age": "25", "city": "New York"},
            {"name": "Bob", "age": "30", "city": "San Francisco"},
        ]

        self.test_data_3 = [
            {"name": "Alice", "age": "25", "city": "New York"},
            {"name": "B" * 50, "age": "30", "city": "San Francisco"},
        ]

    def test_small_character_limit(self):
        result = limit_data_size(self.test_data_2, character_limit=5)
        self.assertEqual(result, [{"name": "A", "age": "2", "city": "N"}])

    def test_larger_character_limit(self):
        result = limit_data_size(self.test_data_1, character_limit=150)
        expected = [
            {"name": "Alice", "age": "25", "city": "New York"},
            {"name": "Bob", "age": "30", "city": "San Francisco"},
            {"name": "Charlie", "age": "35", "city": "Los Angeles"},
            {"name": "Daisy", "age": "40", "city": "Houston"},
        ]
        self.assertEqual(result, expected)

    def test_very_long_single_field(self):
        result = limit_data_size(self.test_data_3, character_limit=80)
        expected = [{"name": "Alice", "age": "25", "city": "New York"}]
        self.assertEqual(result, expected)

    def test_empty_rows_do_not_increase_the_budget(self):
        self.assertEqual(limit_data_size([{}, {"k": "12"}], character_limit=2), [{}])


class TestCsvDumps(unittest.TestCase):
    def test_normalizes_line_endings(self):
        output = csv_dumps([{"a": "1", "b": "2"}])
        self.assertNotIn("\r", output)

    def test_too_many_fields_returns_error_string(self):
        row = {f"col{i}": "x" for i in range(40)}
        output = csv_dumps([row], character_limit=20)
        self.assertIsInstance(output, str)
        self.assertIn("character limit", output)

    def test_heterogeneous_dicts_use_union_of_keys(self):
        output = csv_dumps([{"a": 1}, {"b": 2, "c": 3}])
        expected = "```csv\na,b,c\n1,,\n,2,3\n```"
        self.assertEqual(output, expected)

    def test_disjoint_keys_respect_character_limit(self):
        # The union header pads every row with one cell per column, so rows
        # with mostly disjoint keys can exceed the limit after serialization
        data = [{f"key{i}": "v"} for i in range(200)]
        output = csv_dumps(data, character_limit=1000)
        self.assertLessEqual(len(output), 1200)
        self.assertTrue(output.startswith("```csv"))
        self.assertIn("rows displayed", output)

    def test_sparse_prefix_keeps_column_order_quoting_and_exact_row_count(self):
        data = [{"b": "x,y"}, {"a": '"'}] + [{key: 1} for key in "cdefgh"]
        output = csv_dumps(data, character_limit=18)
        self.assertEqual(
            output,
            '```csv\nb,a\n"x,y",\n,""""\n```\n\n... 2 of 8 rows displayed.',
        )


plot_widget = """
> PLOT_WIDGET(
    name="Distribution of stations per city",
    outputType="Doughnut2d",
    sql="SELECT city, COUNT(*) FROM public.station GROUP BY city",
    params={"xAxisName": "City", "yAxisName":"Number of stations", "xKey":"city", "yKey":"count"}
)
"""


class TestParseFunction(unittest.TestCase):
    def test_no_arguments(self):
        text = """
        > FUNCTION()
        """
        # Except raises ValueError
        with self.assertRaises(ValueError):
            parse_function(text)

    def test_single_argument(self):
        text = """
        > FUNCTION(name="single argument")
        """
        result = parse_function(text)
        expected = {"name": "FUNCTION", "arguments": {"name": "single argument"}}
        self.assertEqual(result, expected)

    def test_multiple_arguments(self):
        text = """
        > FUNCTION(name="argument1", another="argument2")
        """
        result = parse_function(text)
        expected = {
            "name": "FUNCTION",
            "arguments": {"name": "argument1", "another": "argument2"},
        }
        self.assertEqual(result, expected)

    def test_multiple_arguments_with_newlines(self):
        text = """
        > FUNCTION(
            name="argument1",
            another="argument2"
        )
        """
        result = parse_function(text)
        expected = {
            "name": "FUNCTION",
            "arguments": {"name": "argument1", "another": "argument2"},
        }
        self.assertEqual(result, expected)

    def test_multiline_argument(self):
        text = """
        > FUNCTION(name="argument1", query=```SELECT column
        FROM "table";
        ```)
        """
        result = parse_function(text)
        expected = {
            "name": "FUNCTION",
            "arguments": {
                "name": "argument1",
                "query": 'SELECT column         FROM "table";         ',
            },
        }
        self.assertEqual(result, expected)

    def test_multiline_with_other_arguments(self):
        text = """
        > FUNCTION(name="argument1", description="describes something", query=```SELECT column
        FROM table;
        ```)
        """
        result = parse_function(text)
        expected = {
            "name": "FUNCTION",
            "arguments": {
                "name": "argument1",
                "description": "describes something",
                "query": "SELECT column         FROM table;         ",
            },
        }
        self.assertEqual(result, expected)

    def test_parse_function(self):
        text = """
        > SQL_QUERY(name="installation_date column examples", query=```SELECT installation_date
        FROM public.station
        ORDER BY RANDOM()
        LIMIT 5;
        ```)
        """
        result = parse_function(text)
        expected = {
            "name": "SQL_QUERY",
            "arguments": {
                "name": "installation_date column examples",
                "query": "SELECT installation_date         FROM public.station         ORDER BY RANDOM()         LIMIT 5;         ",
            },
        }
        self.assertEqual(result, expected)

    def test_numeric_argument(self):
        text = """
        > FUNCTION(name="a", count=5, ratio=0.5)
        """
        result = parse_function(text)
        self.assertEqual(result["arguments"]["count"], 5)
        self.assertEqual(result["arguments"]["ratio"], 0.5)

    def test_parse_array(self):
        text = """
        > SQL_QUERY(name=["installation_date column examples", "another name"], test="one")
        """
        result = parse_function(text)
        expected = {
            "name": "SQL_QUERY",
            "arguments": {
                "name": ["installation_date column examples", "another name"],
                "test": "one",
            },
        }
        self.assertEqual(result, expected)

    def test_plot_widget(self):
        result = parse_function(plot_widget)
        expected = {
            "name": "PLOT_WIDGET",
            "arguments": {
                "name": "Distribution of stations per city",
                "outputType": "Doughnut2d",
                "sql": "SELECT city, COUNT(*) FROM public.station GROUP BY city",
                "params": {
                    "xAxisName": "City",
                    "yAxisName": "Number of stations",
                    "xKey": "city",
                    "yKey": "count",
                },
            },
        }
        self.assertDictEqual(result, expected)


def empty_function(test):  # No type hinting, no docstring
    return "empty"


def sums(a: int, b: int = 1):
    """Adds a + b"""
    return a + b


def function_with_description_and_default_value(a: int, b: int = 1):
    """Adds a + b
    Args:
        a: The first number to add
        b: The second number to add, defaults to 1
    Returns:
        The sum of a and b
    """
    return a + b


# We should ignore from_response argument
def function_with_from_response(a: int, from_response: Message):
    """
    Args:
        a: The number to return
        from_response: The message which triggered the function call
    Returns:
        The number a
    """
    return a


class RandomClass:
    def __init__(self, content: str):
        self.content = content


def function_with_class(a: int, b: RandomClass):
    """
    Args:
        a: The number to return
        b: The message which triggered the function call
    Returns:
        The number a
    """
    return a


class RandomClassInheritedFromBaseModel(BaseModel):
    def __init__(self, content: str):
        self.content = content


def function_with_class_inherited_from_base_model(
    a: int, b: RandomClassInheritedFromBaseModel
):
    """
    Args:
        a: The number to return
        b: The message which triggered the function call
    Returns:
        The number a
    """
    return a


def function_with_multiline_param_description(query: str, limit: int = 10):
    """Run a SQL query.

    Args:
        query: The SQL query to execute.
            Only a single statement is allowed;
            multiple statements raise an error.
        limit: Maximum number of rows returned.
    Returns:
        The query results.
    """
    return query


def function_with_colon_in_continuation(query: str):
    """Run a SQL query.

    Args:
        query: The SQL query to execute.
            Note: only SELECT statements are supported.
    """
    return query


def function_with_type_suffix(count: int):
    """Count things.

    Args:
        count (int): Number of items to count.
    """
    return count


def function_with_unknown_param(a: int):
    """Adds things.

    Args:
        a: The first number.
        b: A parameter that does not exist in the signature.
    """
    return a


def function_with_stray_args_line(a: int):
    """Adds things.

    Args:
        a: The first number.
    stray line that belongs to no parameter
    """
    return a


def function_with_unknown_subsection(a: int):
    """Adds things.

    Args:
        a: The first number.
        See Also:
            unrelated body that must not leak into the description
    """
    return a


class TestInspectSchema(unittest.TestCase):
    maxDiff = None

    def test_registration_reads_changed_parameter_docs_and_defaults(self):
        def find(limit: int = 1):
            """Find rows."""

        inspect_schema(find)
        find.__doc__ = "Find rows.\n\nArgs:\n    limit: Maximum rows"
        find.__defaults__ = (5,)
        prop = inspect_schema(find)["parameters"]["properties"]["limit"]
        self.assertEqual(prop["description"], "Maximum rows")
        self.assertEqual(prop["default"], 5)

    def test_mutable_parameter_defaults_are_read_on_each_registration(self):
        values = ["one"]

        def find(tags: list[str] = values):
            pass

        inspect_schema(find)
        values.append("two")
        prop = inspect_schema(find)["parameters"]["properties"]["tags"]
        self.assertEqual(prop["default"], ["one", "two"])

    def test_inspect_schema(self):
        result = inspect_schema(sums)
        expected = {
            "name": "sums",
            "description": "Adds a + b",
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "a": {"title": "A", "type": "integer"},
                    "b": {"default": 1, "title": "B", "type": "integer"},
                },
                "required": ["a"],
                "title": "Input for `sums`",
                "type": "object",
            },
        }
        self.assertEqual(result, expected)

    def test_inspect_schema_empty(self):
        result = inspect_schema(empty_function)
        expected = {
            "name": "empty_function",
            "description": None,
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "test": {"title": "Test"},
                },
                "required": ["test"],
                "title": "Input for `empty_function`",
                "type": "object",
            },
        }
        self.assertEqual(result, expected)

    def test_inspect_schema_with_default_value(self):
        result = inspect_schema(function_with_description_and_default_value)
        expected = {
            "name": "function_with_description_and_default_value",
            "description": "Adds a + b",
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "a": {
                        "title": "A",
                        "type": "integer",
                        "description": "The first number to add",
                    },
                    "b": {
                        "default": 1,
                        "title": "B",
                        "type": "integer",
                        "description": "The second number to add, defaults to 1",
                    },
                },
                "required": ["a"],
                "title": "Input for `function_with_description_and_default_value`",
                "type": "object",
            },
        }
        self.assertDictEqual(result, expected)

    def test_inspect_schema_with_from_response(self):
        result = inspect_schema(function_with_from_response)
        expected = {
            "name": "function_with_from_response",
            "description": None,
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "a": {
                        "title": "A",
                        "type": "integer",
                        "description": "The number to return",
                    },
                },
                "required": ["a"],
                "title": "Input for `function_with_from_response`",
                "type": "object",
            },
        }
        self.assertEqual(result, expected)

    def test_inspect_schema_with_class(self):
        """
        Class should be omitted from the json schema
        """
        result = inspect_schema(function_with_class)
        expected = {
            "name": "function_with_class",
            "description": None,
            "parameters": {
                "additionalProperties": False,
                "properties": {
                    "a": {
                        "description": "The number to return",
                        "title": "A",
                        "type": "integer",
                    }
                },
                "required": ["a"],
                "title": "Input for `function_with_class`",
                "type": "object",
            },
        }
        self.assertEqual(result, expected)

    def test_multiline_param_description_is_accumulated(self):
        result = inspect_schema(function_with_multiline_param_description)
        properties = result["parameters"]["properties"]
        self.assertEqual(
            properties["query"]["description"],
            "The SQL query to execute. Only a single statement is allowed; "
            "multiple statements raise an error.",
        )
        self.assertEqual(
            properties["limit"]["description"],
            "Maximum number of rows returned.",
        )

    def test_continuation_line_with_colon_is_not_a_ghost_parameter(self):
        result = inspect_schema(function_with_colon_in_continuation)
        properties = result["parameters"]["properties"]
        self.assertEqual(list(properties), ["query"])
        self.assertEqual(
            properties["query"]["description"],
            "The SQL query to execute. Note: only SELECT statements are supported.",
        )

    def test_type_suffix_is_stripped_from_parameter_name(self):
        result = inspect_schema(function_with_type_suffix)
        self.assertEqual(
            result["parameters"]["properties"]["count"]["description"],
            "Number of items to count.",
        )

    def test_documented_parameter_missing_from_signature_warns(self):
        with self.assertWarns(UserWarning) as ctx:
            result = inspect_schema(function_with_unknown_param)
        self.assertIn("'b'", str(ctx.warning))
        self.assertNotIn("b", result["parameters"]["properties"])
        self.assertEqual(
            result["parameters"]["properties"]["a"]["description"],
            "The first number.",
        )

    def test_unattributable_args_line_warns(self):
        with self.assertWarns(UserWarning) as ctx:
            result = inspect_schema(function_with_stray_args_line)
        self.assertIn("stray line", str(ctx.warning))
        self.assertEqual(
            result["parameters"]["properties"]["a"]["description"],
            "The first number.",
        )

    def test_unknown_subsection_does_not_leak_into_previous_param(self):
        with self.assertWarns(UserWarning):
            result = inspect_schema(function_with_unknown_subsection)
        self.assertEqual(
            result["parameters"]["properties"]["a"]["description"],
            "The first number.",
        )

    def test_correct_docstrings_do_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            inspect_schema(sums)
            inspect_schema(function_with_description_and_default_value)
            inspect_schema(function_with_from_response)
            inspect_schema(function_with_multiline_param_description)

    def test_inspect_schema_with_class_inherited_from_base_model(self):
        result = inspect_schema(function_with_class_inherited_from_base_model)
        expected = {
            "name": "function_with_class_inherited_from_base_model",
            "description": None,
            "parameters": {
                "additionalProperties": False,
                "$defs": {
                    "RandomClassInheritedFromBaseModel": {
                        "properties": {},
                        "title": "RandomClassInheritedFromBaseModel",
                        "type": "object",
                    }
                },
                "properties": {
                    "a": {
                        "title": "A",
                        "type": "integer",
                        "description": "The number to return",
                    },
                    "b": {
                        "$ref": "#/$defs/RandomClassInheritedFromBaseModel",
                        "description": "The message which triggered the function call",
                    },
                },
                "required": ["a", "b"],
                "title": "Input for `function_with_class_inherited_from_base_model`",
                "type": "object",
            },
        }
        self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
