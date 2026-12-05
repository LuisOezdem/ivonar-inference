from __future__ import annotations

import ast
import json
import math
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date as datetime_date

from .clock import Clock, date_fields, utc_now

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOLS_HEADER = "XML tools:"
FINAL_ANSWER = "final_answer"

CALCULATOR_DEFINITION: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": (
            "Evaluates an arithmetic expression and returns the numeric result. Supports + - * / // % ** and "
            "parentheses, the constants pi and e, and the functions sqrt, log, log10, exp, sin, cos, tan, abs, "
            "round, floor and ceil. Days between two dates: days_between(2026-12-03, 2026-12-25) or "
            "2026-12-25 - 2026-12-03."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": 'The expression to evaluate, for example "(12.5 * 4) / 3".',
                }
            },
            "required": ["expression"],
        },
    },
}

DATETIME_TOOL = "get_current_datetime"
DATETIME_DEFINITION: dict[str, object] = {
    "type": "function",
    "function": {
        "name": DATETIME_TOOL,
        "description": "Returns the current date, the weekday and the current time in UTC.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

FINAL_ANSWER_DEFINITION: dict[str, object] = {
    "type": "function",
    "function": {
        "name": FINAL_ANSWER,
        "description": "Provides a final answer to the given problem.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string", "description": "The final answer to the problem"}},
            "required": ["answer"],
        },
    },
}

BUILTIN_TOOLS = ("calculator", DATETIME_TOOL)
_TOOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]{0,63}$")


class ToolError(Exception):
    pass


def tool_line(definition: Mapping[str, object]) -> str:
    return json.dumps(definition, ensure_ascii=False)


def tools_block(lines: Sequence[str]) -> str:
    return TOOLS_HEADER + "\n" + "\n".join(lines) if lines else ""


def error_result(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


def is_failed_result(content: str) -> bool:
    if not content.lstrip().startswith("{"):
        return False
    try:
        payload = json.loads(content)
    except ValueError:
        return False
    return isinstance(payload, dict) and "error" in payload


def definition_name(definition: Mapping[str, object]) -> str:
    function = definition.get("function")
    if not isinstance(function, Mapping):
        raise ValueError("a tool needs a function object")
    name = function.get("name")
    if not isinstance(name, str) or not _TOOL_NAME.match(name):
        raise ValueError(f"invalid tool name: {name!r}")
    return name


def normalized_definition(tool: Mapping[str, object]) -> dict[str, object]:
    if tool.get("type", "function") != "function":
        raise ValueError("only function tools are supported")
    function = tool.get("function")
    if not isinstance(function, Mapping):
        raise ValueError("a tool needs a function object")
    name = definition_name({"function": function})
    entry: dict[str, object] = {"name": name}
    if function.get("description") is not None:
        entry["description"] = str(function["description"])
    if function.get("parameters") is not None:
        if not isinstance(function["parameters"], Mapping):
            raise ValueError(f"the parameters of {name} must be a JSON schema object")
        entry["parameters"] = function["parameters"]
    return {"type": "function", "function": entry}


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Mapping[str, object]
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    error: str | None = None
    raw_arguments: str | None = None
    argument_list: tuple[object, ...] | None = field(default=None, repr=False, compare=False)

    def arguments_json(self) -> str:
        return json.dumps(dict(self.arguments), ensure_ascii=False)

    def as_openai(self) -> dict[str, object]:
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments_json()}}


_CALL_BLOCK = re.compile(r"<tool_call\b[^>]*>(.*?)</tool_call\s*>", re.IGNORECASE | re.DOTALL)
_OPEN_TAG = re.compile(r"<tool_call\b[^>]*>", re.IGNORECASE)
_FENCE = re.compile(r"^```[A-Za-z]*\s*|\s*```$")
_MAX_BODY = 20_000


def parse_tool_calls(text: str, allow_unclosed: bool = False) -> list[ToolCall]:
    calls: list[ToolCall] = []
    end = 0
    for match in _CALL_BLOCK.finditer(text):
        calls.extend(_parse_block(match.group(1)))
        end = match.end()
    if allow_unclosed:
        opened = _OPEN_TAG.search(text, end)
        if opened is not None:
            calls.extend(_parse_block(text[opened.end() :]))
    return calls


def has_open_call(text: str) -> bool:
    lowered = text.lower()
    opened = lowered.rfind("<tool_call")
    return opened >= 0 and lowered.find(TOOL_CALL_CLOSE, opened) < 0


def _parse_block(body: str) -> list[ToolCall]:
    raw = _FENCE.sub("", body.strip())
    payloads = _load_objects(raw)
    if not payloads:
        return [ToolCall(name="", arguments={}, error="the tool call is not a JSON object")]
    return [_call_from_payload(payload) for payload in payloads]


def _call_from_payload(payload: dict) -> ToolCall:
    function = payload.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        payload = function
    name = payload.get("name")
    if not isinstance(name, str) and isinstance(function, str):
        name = function
    if not isinstance(name, str) or not name.strip():
        return ToolCall(name="", arguments={}, error='the tool call has no "name"')
    name = name.strip()
    arguments = next((payload[key] for key in ("arguments", "parameters", "args", "input") if key in payload), {})
    if isinstance(arguments, str):
        if not arguments.strip():
            arguments = {}
        else:
            loaded = _load_objects(arguments)
            if not loaded or len(loaded) != 1:
                return ToolCall(name=name, arguments={}, error='"arguments" must be a JSON object', raw_arguments=arguments)
            arguments = loaded[0]
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        listed = tuple(arguments) if isinstance(arguments, list) else None
        return ToolCall(name=name, arguments={}, error='"arguments" must be a JSON object', argument_list=listed)
    return ToolCall(name=name, arguments=arguments)


def _load_objects(text: str) -> list[dict] | None:
    text = text.strip()
    if not text or len(text) > _MAX_BODY:
        return None
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        return list(value)
    objects: list[dict] = []
    position = text.find("{")
    decoder = json.JSONDecoder(strict=False)
    while position >= 0:
        try:
            value, end = decoder.raw_decode(text, position)
        except ValueError:
            repaired = _repair_json(text[position:])
            if repaired is not None:
                try:
                    value = decoder.raw_decode(repaired)[0]
                except ValueError:
                    value = None
                if isinstance(value, dict):
                    objects.append(value)
            break
        if isinstance(value, dict):
            objects.append(value)
        rest = text[end:].lstrip(" \t\r\n,;")
        if not rest.startswith("{"):
            break
        position = len(text) - len(rest)
    return objects or None


_PYTHON_WORDS = {"True": "true", "False": "false", "None": "null"}


def _repair_json(text: str) -> str | None:
    out: list[str] = []
    stack: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote is not None:
            if char == "\\" and index + 1 < len(text):
                following = text[index + 1]
                out.append("'" if quote == "'" and following == "'" else char + following)
                index += 2
                continue
            if char == quote:
                out.append('"')
                quote = None
            elif char == '"':
                out.append('\\"')
            elif char == "\n":
                out.append("\\n")
            else:
                out.append(char)
            index += 1
            continue
        if char in "\"'":
            quote = char
            out.append('"')
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
            out.append(char)
        elif char in "}]":
            if not stack or stack[-1] != char:
                return None
            while out and out[-1].isspace():
                out.pop()
            if out and out[-1] == ",":
                out.pop()
            stack.pop()
            out.append(char)
            if not stack:
                return "".join(out)
        elif char.isalpha() or char == "_":
            word_end = index
            while word_end < len(text) and (text[word_end].isalnum() or text[word_end] == "_"):
                word_end += 1
            word = text[index:word_end]
            out.append(_PYTHON_WORDS.get(word, word))
            index = word_end
            continue
        else:
            out.append(char)
        index += 1
    if quote is not None or not stack:
        return None
    while out and (out[-1].isspace() or out[-1] == ","):
        out.pop()
    return "".join(out) + "".join(reversed(stack))


def tool_call_text(name: str, arguments: object) -> str:
    if isinstance(arguments, str):
        loaded = _load_objects(arguments) if arguments.strip() else [{}]
        arguments = loaded[0] if loaded and len(loaded) == 1 else arguments
    body = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"{TOOL_CALL_OPEN}\n{body}\n{TOOL_CALL_CLOSE}"


class VisibleText:
    def __init__(self) -> None:
        self.shown = ""
        self._buffer = ""
        self._hidden = False
        self._round_start = True

    def feed(self, delta: str) -> str:
        self._buffer += delta
        out = ""
        while self._buffer:
            if self._hidden:
                close = self._buffer.find(TOOL_CALL_CLOSE)
                if close < 0:
                    self._buffer = self._buffer[-(len(TOOL_CALL_CLOSE) - 1) :]
                    break
                self._buffer = self._buffer[close + len(TOOL_CALL_CLOSE) :]
                self._hidden = False
                continue
            opened = self._buffer.find(TOOL_CALL_OPEN)
            if opened >= 0:
                out += self._buffer[:opened]
                self._buffer = self._buffer[opened + len(TOOL_CALL_OPEN) :]
                self._hidden = True
                continue
            keep = _partial_suffix(self._buffer, TOOL_CALL_OPEN)
            out += self._buffer[: len(self._buffer) - keep]
            self._buffer = self._buffer[len(self._buffer) - keep :]
            break
        return self._emit(out)

    def add(self, text: str) -> str:
        return self._emit(text)

    def next_round(self) -> str:
        out = "" if self._hidden else self._buffer
        self._buffer = ""
        self._hidden = False
        shown = self._emit(out)
        self._round_start = True
        return shown

    def _emit(self, text: str) -> str:
        if self._round_start:
            text = text.lstrip()
            if not text:
                return ""
            if self.shown.strip():
                text = "\n\n" + text
            self._round_start = False
            self.shown = self.shown.rstrip()
        self.shown += text
        return text


def _partial_suffix(text: str, token: str) -> int:
    for size in range(min(len(text), len(token) - 1), 0, -1):
        if token.startswith(text[-size:]):
            return size
    return 0


_MAX_EXPRESSION = 500
_MAX_EXPONENT = 10_000
_MAX_INT_BITS = 4_000
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_SYMBOLS = str.maketrans(
    {
        "\u00d7": "*",
        "\u22c5": "*",
        "\u00b7": "*",
        "\u2217": "*",
        "\u2715": "*",
        "\u00f7": "/",
        "\u2236": "/",
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2012": "-",
        "\u00a0": " ",
        "\u202f": " ",
        "\u2009": " ",
        "[": "(",
        "]": ")",
        "{": "(",
        "}": ")",
        "$": " ",
        "\u20ac": " ",
        "\u00a3": " ",
        "\u00a5": " ",
    }
)
_SPELLED = (
    ("\u03c0", " pi "),
    ("\u221a", " sqrt "),
    ("\u00b2", "**2"),
    ("\u00b3", "**3"),
    ("^", "**"),
)
_CALC_TOKEN = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>\*\*|//|[-+*/%(),]))"
)
_PERCENT_FOLLOWERS = {None, "+", "-", "*", "/", "//", "**", ")", ","}


_DATE_TEXT = r"""["']?\d{4}-\d{1,2}-\d{1,2}["']?"""
_DATE_TOKEN = re.compile(rf"(?<![\w.]){_DATE_TEXT}(?![\w.])")
_DAYS_BETWEEN = re.compile(rf"\bdays_between\s*\(\s*({_DATE_TEXT})\s*,\s*({_DATE_TEXT})\s*\)")
_DATE_DIFFERENCE = re.compile(
    rf"(^\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*=(?!=))?\s*|[(,]\s*)(?<![\w.])({_DATE_TEXT})\s*-\s*({_DATE_TEXT})(?![\w.])"
    r"(?=\s*(?:[),]|[=?\s]*$))"
)
DATE_USAGE = "dates only work as a difference: days_between(2026-12-03, 2026-12-25) or 2026-12-25 - 2026-12-03"


def _day_number(text: str) -> int:
    bare = text.strip("\"'")
    year, month, day = (int(part) for part in bare.split("-"))
    try:
        return datetime_date(year, month, day).toordinal()
    except ValueError as exc:
        raise ToolError(f"{bare} is not a valid date") from exc


def _is_date(text: str) -> bool:
    try:
        _day_number(text)
    except ToolError:
        return False
    return True


def _dates_to_days(text: str) -> str:
    def between(match: re.Match[str]) -> str:
        return f"({_day_number(match.group(2)) - _day_number(match.group(1))})"

    def difference(match: re.Match[str]) -> str:
        return f"{match.group(1)}({_day_number(match.group(2)) - _day_number(match.group(3))})"

    text = _DAYS_BETWEEN.sub(between, text)
    if re.search(r"\bdays_between\b", text):
        raise ToolError("days_between takes exactly two dates, like days_between(2026-12-03, 2026-12-25)")
    text = _DATE_DIFFERENCE.sub(difference, text)
    if any(_is_date(match.group(0)) for match in _DATE_TOKEN.finditer(text)):
        raise ToolError(DATE_USAGE)
    return text


def _calc_tokens(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _CALC_TOKEN.match(text, position)
        if match is None or match.end() == position:
            raise ToolError(f"unexpected character {text[position:].strip()[:1]!r}")
        kind = match.lastgroup or "op"
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


def normalize_expression(expression: str) -> str:
    text = _dates_to_days(expression.translate(_SYMBOLS))
    text = re.sub("\u221a" + r"\s*(\d+(?:\.\d+)?|pi\b|e\b)", r"sqrt(\1)", text)
    for symbol, spelled in _SPELLED:
        text = text.replace(symbol, spelled)
    text = _THOUSANDS.sub("", text)
    text = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(.])", "*", text)
    text = re.sub(r"%\s*of\b", "% *", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=(?!=)", "", text)
    text = re.sub(r"(?:=\s*\??\s*)+$", "", text.strip()).strip()
    text = text.rstrip("?").strip()
    tokens = _calc_tokens(text)
    out: list[str] = []
    for index, (kind, value) in enumerate(tokens):
        following = tokens[index + 1][1] if index + 1 < len(tokens) else None
        if kind == "op" and value == "%" and out and following in _PERCENT_FOLLOWERS:
            previous = tokens[index - 1]
            if previous[0] == "number":
                out[-1] = f"({out[-1]}/100)"
                continue
            if previous[1] == ")":
                depth = 0
                for start in range(len(out) - 1, -1, -1):
                    depth += {")": 1, "(": -1}.get(out[start], 0)
                    if depth == 0:
                        break
                out[start:] = ["(", *out[start:], "/100", ")"]
                continue
        if out and _implied_product(tokens[index - 1], (kind, value)):
            out.append("*")
        out.append(value)
    return " ".join(out)


def _implied_product(previous: tuple[str, str], current: tuple[str, str]) -> bool:
    before = previous[0] == "number" or previous[1] == ")" or (previous[0] == "name" and previous[1] in _CONSTANTS)
    after = current[0] in {"number", "name"} or current[1] == "("
    return before and after and not (previous[0] == "number" and current[0] == "number")


def _round(value: float, digits: int | None = None) -> float:
    if digits is None:
        return round(value)
    if not isinstance(digits, int) or abs(digits) > 100:
        raise ToolError("round takes a whole number of digits")
    return round(value, digits)


def _log(value: float, base: float | None = None) -> float:
    return math.log(value) if base is None else math.log(value, base)


def _factorial(value: float) -> int:
    if value != int(value) or not 0 <= value <= 500:
        raise ToolError("factorial takes a whole number from 0 to 500")
    return math.factorial(int(value))


_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": _log,
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": _round,
    "floor": math.floor,
    "ceil": math.ceil,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "degrees": math.degrees,
    "radians": math.radians,
    "hypot": math.hypot,
    "factorial": _factorial,
    "pow": lambda base, exponent: _power(base, exponent),
    "min": min,
    "max": max,
}
_VARIADIC = {"min", "max"}


def _check_size(value: int | float) -> int | float:
    if isinstance(value, int) and value.bit_length() > _MAX_INT_BITS:
        raise ToolError("the result is too large")
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolError("the result is not a finite number")
    return value


def _power(base: int | float, exponent: int | float) -> int | float:
    if abs(exponent) > _MAX_EXPONENT:
        raise ToolError("the exponent is too large")
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0 and abs(base) > 1:
        if exponent * math.log2(abs(base)) > _MAX_INT_BITS:
            raise ToolError("the result is too large")
    if base == 0 and exponent < 0:
        raise ToolError("division by zero")
    result = base**exponent
    if isinstance(result, complex):
        raise ToolError("the result is not a real number")
    return result


_BINARY: dict[type, Callable[[int | float, int | float], int | float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: _power,
}


def _evaluate(node: ast.AST, depth: int = 0) -> int | float:
    if depth > 60:
        raise ToolError("the expression is nested too deeply")
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError("only numbers are allowed")
        return _check_size(node.value)
    if isinstance(node, ast.Name):
        if node.id not in _CONSTANTS:
            raise ToolError(f"unknown name: {node.id}")
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, depth + 1)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _evaluate(node.left, depth + 1)
        right = _evaluate(node.right, depth + 1)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ToolError("division by zero")
        if isinstance(node.op, ast.Mult) and isinstance(left, int) and isinstance(right, int):
            if left.bit_length() + right.bit_length() > _MAX_INT_BITS + 1:
                raise ToolError("the result is too large")
        return _check_size(_BINARY[type(node.op)](left, right))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise ToolError("only the listed functions can be called")
        most = 20 if node.func.id in _VARIADIC else 2
        if node.keywords or not 1 <= len(node.args) <= most:
            raise ToolError(f"{node.func.id} takes one or two plain arguments")
        arguments = [_evaluate(argument, depth + 1) for argument in node.args]
        return _check_size(_FUNCTIONS[node.func.id](*arguments))
    raise ToolError(f"unsupported syntax: {type(node).__name__}")


def format_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return "{:.10g}".format(value)


def evaluate_expression(expression: str) -> int | float:
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("the expression is empty")
    if len(expression) > _MAX_EXPRESSION:
        raise ToolError(f"the expression is longer than {_MAX_EXPRESSION} characters")
    try:
        text = normalize_expression(expression)
    except ToolError as exc:
        raise ToolError(f"the expression is not valid arithmetic: {exc}") from exc
    if not text:
        raise ToolError("the expression is empty")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ToolError("the expression is not valid arithmetic") from exc
    try:
        return _evaluate(tree)
    except ToolError:
        raise
    except ZeroDivisionError as exc:
        raise ToolError("division by zero") from exc
    except OverflowError as exc:
        raise ToolError("the result is too large") from exc
    except (ValueError, TypeError) as exc:
        raise ToolError(str(exc) or "the expression cannot be evaluated") from exc
    except RecursionError as exc:
        raise ToolError("the expression is nested too deeply") from exc


def current_datetime(clock: Clock = utc_now) -> str:
    return json.dumps(date_fields(clock()), ensure_ascii=False)


def calculator(expression: object) -> str:
    try:
        value = evaluate_expression(expression if isinstance(expression, str) else str(expression))
    except ToolError as exc:
        return error_result(str(exc))
    return json.dumps({"result": format_number(value)}, ensure_ascii=False)


@dataclass
class ToolConfig:
    calculator: bool = True
    max_rounds: int = 5
    clock: bool = True
    now: Clock = utc_now

    def __post_init__(self) -> None:
        if self.max_rounds < 0:
            raise ValueError("tool limits must be positive")

    def enabled(self) -> tuple[str, ...]:
        names = []
        if self.calculator:
            names.append("calculator")
        if self.clock:
            names.append(DATETIME_TOOL)
        return tuple(names)

    def handlers(self, names: Iterable[str]) -> dict[str, Callable[[Mapping[str, object]], str]]:
        table: dict[str, Callable[[Mapping[str, object]], str]] = {
            "calculator": lambda arguments: calculator(_argument(arguments, "expression")),
            DATETIME_TOOL: lambda arguments: current_datetime(self.now),
        }
        return {name: table[name] for name in names if name in table}

    def toolbox(
        self,
        builtin: Iterable[str] | None = None,
        client: Sequence[Mapping[str, object]] = (),
        prefix: str = "",
    ) -> Toolbox:
        wanted = self.enabled() if builtin is None else tuple(builtin)
        wanted = tuple(name for name in BUILTIN_TOOLS if name in wanted) + tuple(
            name for name in wanted if name not in BUILTIN_TOOLS
        )
        for name in wanted:
            if name not in BUILTIN_TOOLS:
                raise ValueError(f"unknown built-in tool: {name}")
            if name not in self.enabled():
                raise ValueError(f"the {name} tool is unavailable because it is turned off")
        client_definitions = [normalized_definition(tool) for tool in client]
        client_names = {definition_name(definition) for definition in client_definitions}
        builtin_definitions = {
            "calculator": CALCULATOR_DEFINITION,
            DATETIME_TOOL: DATETIME_DEFINITION,
        }
        server_names = [name for name in wanted if name not in client_names]
        definitions = [builtin_definitions[name] for name in server_names]
        definitions.extend(client_definitions)
        return Toolbox(
            definitions=tuple(definitions),
            handlers=self.handlers(server_names),
            client_names=frozenset(client_names),
            max_rounds=self.max_rounds,
            prefix=prefix,
        )


@dataclass(frozen=True)
class Toolbox:
    definitions: tuple[Mapping[str, object], ...] = ()
    handlers: Mapping[str, Callable[[Mapping[str, object]], str]] = field(default_factory=dict)
    client_names: frozenset[str] = frozenset()
    max_rounds: int = 5
    prefix: str = ""

    @property
    def lines(self) -> tuple[str, ...]:
        return tuple(tool_line(definition) for definition in self.definitions)

    @property
    def active(self) -> bool:
        return bool(self.definitions or self.prefix)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(definition_name(definition) for definition in self.definitions)

    def is_client(self, name: str) -> bool:
        return name in self.client_names

    def is_final(self, name: str) -> bool:
        return name == FINAL_ANSWER and name not in self.client_names

    def prepare(self, call: ToolCall) -> ToolCall:
        if not call.name:
            return call
        names = self.names
        name = _declared_name(call.name, names)
        if name is None:
            routed = self._days_between_call(call)
            if routed is not None:
                return self.prepare(routed)
            listed = ", ".join(names) if names else "none"
            return replace(call, error=f'unknown tool "{call.name}"; the available tools are: {listed}')
        call = replace(call, name=name)
        definition = next(item for item in self.definitions if definition_name(item) == name)
        function = definition.get("function")
        parameters = function.get("parameters") if isinstance(function, Mapping) else None
        if not isinstance(parameters, Mapping):
            return call
        properties = parameters.get("properties")
        properties = properties if isinstance(properties, Mapping) else {}
        required = [item for item in parameters.get("required") or () if isinstance(item, str)]
        arguments = dict(call.arguments)
        if call.error is not None:
            if call.raw_arguments is None:
                return call
            single = required if len(required) == 1 else list(properties) if len(properties) == 1 else []
            if len(single) != 1:
                return call
            arguments = {single[0]: call.raw_arguments}
            call = replace(call, error=None)
        if len(arguments) == 1 and len(required) == 1 and required[0] not in arguments and not properties.keys() & arguments.keys():
            arguments = {required[0]: next(iter(arguments.values()))}
        for key, value in list(arguments.items()):
            spec = properties.get(key)
            if isinstance(spec, Mapping):
                arguments[key] = _coerced(value, spec.get("type"))
        missing = [item for item in required if item not in arguments]
        if missing:
            return replace(call, arguments=arguments, error=_usage(name, f'missing the required argument "{missing[0]}"', properties, required))
        for key, value in arguments.items():
            spec = properties.get(key)
            if isinstance(spec, Mapping) and isinstance(spec.get("enum"), list) and value not in spec["enum"]:
                choices = ", ".join(json.dumps(item, ensure_ascii=False) for item in spec["enum"])
                return replace(call, arguments=arguments, error=f'"{key}" must be one of {choices}')
        if parameters.get("additionalProperties") is False:
            unknown = [key for key in arguments if key not in properties]
            if unknown:
                return replace(call, arguments=arguments, error=_usage(name, f'unknown argument "{unknown[0]}"', properties, required))
        return replace(call, arguments=arguments)

    def _days_between_call(self, call: ToolCall) -> ToolCall | None:
        if not _is_days_between(call.name) or "calculator" not in self.names or self.is_client("calculator"):
            return None
        if call.argument_list is not None:
            dates = _ISO_DATE.findall(json.dumps(list(call.argument_list), ensure_ascii=False, default=str))
        elif call.raw_arguments is not None:
            dates = _ISO_DATE.findall(call.raw_arguments)
        else:
            dates = _named_dates(call.arguments)
        if len(dates) != 2:
            return None
        expression = f"days_between({dates[0]}, {dates[1]})"
        return replace(
            call, name="calculator", arguments={"expression": expression}, error=None, raw_arguments=None, argument_list=None
        )

    def execute(self, call: ToolCall) -> str:
        call = self.prepare(call)
        if call.error is not None:
            return error_result(call.error)
        handler = self.handlers.get(call.name)
        if handler is None:
            return error_result(f"the tool {call.name} cannot run here")
        try:
            return str(handler(call.arguments))
        except ToolError as exc:
            return error_result(str(exc))
        except Exception as exc:
            return error_result(f"{call.name} failed: {type(exc).__name__}")


_ISO_DATE = re.compile(r"(?<![\w.])\d{4}-\d{1,2}-\d{1,2}(?![\w.])")


def _is_days_between(name: str) -> bool:
    return name.strip().split(".")[-1].replace("-", "_").replace(" ", "_").lower() == "days_between"


_START_WORDS = frozenset({"start", "from", "begin", "since", "first", "1"})
_END_WORDS = frozenset({"end", "to", "until", "till", "second", "2"})


def _date_role(key: object) -> str | None:
    words = re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1_\2", str(key)).lower())
    roles = set()
    for word in words:
        if word != "date" and word.startswith("date"):
            word = word[4:]
        elif word != "date" and word.endswith("date"):
            word = word[:-4]
        if word in _START_WORDS:
            roles.add("start")
        elif word in _END_WORDS:
            roles.add("end")
    return roles.pop() if len(roles) == 1 else None


def _named_dates(arguments: Mapping[str, object]) -> list[str]:
    found: list[tuple[str | None, str]] = []
    for key, value in arguments.items():
        role = None if isinstance(value, list) else _date_role(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str):
                text = item.strip().strip("\"'")
                if _ISO_DATE.fullmatch(text):
                    found.append((role, text))
    if len(found) == 2 and found[0][0] != found[1][0] and (found[0][0] == "end" or found[1][0] == "start"):
        found.reverse()
    return [text for _, text in found]


def _declared_name(name: str, names: Sequence[str]) -> str | None:
    if name in names:
        return name
    candidates = {name.strip(), name.strip().split(".")[-1], name.strip().replace("-", "_").replace(" ", "_")}
    for candidate in candidates:
        matches = [declared for declared in names if declared.lower() == candidate.lower()]
        if len(matches) == 1:
            return matches[0]
    return None


def _coerced(value: object, declared: object) -> object:
    kinds = declared if isinstance(declared, list) else [declared]
    if "string" in kinds and isinstance(value, (int, float)) and not isinstance(value, bool):
        return format_number(value) if isinstance(value, float) else str(value)
    if isinstance(value, str) and ("number" in kinds or "integer" in kinds):
        text = value.strip().replace(",", "")
        try:
            number = float(text)
        except ValueError:
            return value
        if "integer" in kinds and number.is_integer():
            return int(number)
        return number if "number" in kinds else value
    if isinstance(value, str) and "boolean" in kinds and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return value


def _usage(name: str, problem: str, properties: Mapping[str, object], required: Sequence[str]) -> str:
    shown = ", ".join(f'"{key}"' + ("" if key in required else " (optional)") for key in properties) or "none"
    return f"{problem}; {name} takes the arguments {shown}"


def _argument(arguments: Mapping[str, object], key: str) -> object:
    if key in arguments:
        return arguments[key]
    if len(arguments) == 1:
        return next(iter(arguments.values()))
    return ""


def final_answer_text(call: ToolCall) -> str:
    value = call.arguments.get("answer", call.arguments.get("text", ""))
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
