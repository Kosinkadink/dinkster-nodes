"""Text nodes with the interfaces and behavior of ComfyUI core nodes."""

from __future__ import annotations

import json
import re
import string
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from typing import cast

from dinkster_api.v1 import (
    ARRAY_TYPE,
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    DICT_TYPE,
    JSON_TYPE,
    BooleanWidget,
    ComboWidget,
    Formula,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Named,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    StringWidget,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as COMBO
from dinkster_pack_helpers.declaration_types import INT as INT
from dinkster_pack_helpers.declaration_types import STRING as STRING

_ASCII_CHARACTERS = {chr(code): True for code in range(128)}
_ASCII_WHITESPACE = " \t\n\r\v\f\x1c\x1d\x1e\x1f"


def _text(name: str, *, multiline: bool = True, default: str | None = None) -> Input:
    return Input(name, STRING, default=default, widget=StringWidget(multiline=multiline))


def _combo(name: str, options: tuple[str, ...]) -> Input:
    return Input(name, COMBO, widget=ComboWidget(options=options))


def _regex_inputs(*, optional: bool = False) -> tuple[Input, ...]:
    return tuple(
        Input(
            name,
            BOOLEAN,
            required=not optional,
            default=default,
            widget=BooleanWidget(label_on="on", label_off="off"),
        )
        for name, default in (("case_insensitive", True), ("multiline", False), ("dotall", False))
    )


def _regex_flags(case_insensitive: bool, multiline: bool, dotall: bool) -> int:
    return (
        (re.IGNORECASE if case_insensitive else 0)
        | (re.MULTILINE if multiline else 0)
        | (re.DOTALL if dotall else 0)
    )


def _join_string_case(
    count: int, list_output: bool, when: ReplacementPredicate | None, warning: str
) -> ReplacementCase:
    members = tuple(string.ascii_lowercase[:count])
    return ReplacementCase.build(
        "dinkster.utilities.create_list" if list_output else "dinkster.text.string_format",
        when=when,
        nodes=(
            {}
            if list_output
            else {"delimiter": ReplacementNode.build("dinkster.utilities.primitive_string")}
        ),
        inputs=(
            {}
            if list_output
            else {
                "f_string": MappingSource.constant(
                    "{z}".join("{" + name + "}" for name in members)
                ),
                "delimiter:value": MappingSource.copy("delimiter"),
            }
        ),
        input_families={
            "inputs" if list_output else "values": InputFamilyMapping.from_members(
                *(
                    InputFamilyMember.build(
                        f"input{index}" if list_output else name,
                        inputs={
                            "input" if list_output else "value": MappingSource.link(
                                f"string_{index + 1}"
                            )
                        },
                    )
                    for index, name in enumerate(members)
                ),
                *(() if list_output else (InputFamilyMember.build("z", inputs={}),)),
            )
        },
        links=() if list_output else (ReplacementLink("delimiter:STRING", "values.z"),),
        outputs={"list" if list_output else "STRING": "string"},
        warning=warning,
    )


def _join_string_cases() -> tuple[ReplacementCase, ...]:
    cases: list[ReplacementCase] = []
    for count in range(2, 26):
        for list_output in (False, True):
            for missing in (False,) if list_output else (True, False):
                for wired in (True, False):
                    connected = ReplacementPredicate.any_of(
                        *(
                            ReplacementPredicate.input_connected(f"string_{index}")
                            for index in range(2, count + 1)
                        )
                    )
                    unwired = ReplacementPredicate.any_of(
                        *(
                            ReplacementPredicate.not_(
                                ReplacementPredicate.input_connected(f"string_{index}")
                            )
                            for index in range(1, count + 1)
                        )
                    )
                    messages: list[str] = []
                    if wired:
                        messages.append(
                            "Empty text after the first is kept as a list item."
                            if list_output
                            else "Empty text after the first adds a separator."
                        )
                    if missing:
                        messages.append("Unwired text becomes 'None'.")
                    cases.append(
                        _join_string_case(
                            count,
                            list_output,
                            ReplacementPredicate.all_of(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("inputcount")
                                ),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("return_list")
                                ),
                                ReplacementPredicate.value_equals("inputcount", count),
                                ReplacementPredicate.value_equals("return_list", list_output),
                                connected if wired else ReplacementPredicate.not_(connected),
                                *(
                                    ()
                                    if list_output
                                    else (
                                        unwired if missing else ReplacementPredicate.not_(unwired),
                                    )
                                ),
                            ),
                            " ".join(messages),
                        )
                    )
    for list_mode in (True, False):
        cases.append(
            _join_string_case(
                2,
                False,
                ReplacementPredicate.any_of(
                    ReplacementPredicate.input_connected("return_list"),
                    ReplacementPredicate.value_equals("return_list", True),
                )
                if list_mode
                else None,
                "Only the first two inputs become text."
                + (" List mode is not kept." if list_mode else ""),
            )
        )
    return tuple(cases)


class StringFormat(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_format",
            display_name="Format Text",
            category="text",
            body=(
                Output("STRING", STRING, own_row=True),
                Group(
                    "values",
                    value=Input("value", TypeExpr.wildcard(), required=False),
                    min_members=0,
                    keys=Named(tuple(string.ascii_lowercase)),
                ),
                _text("f_string", default="{a}"),
            ),
        )
        schema = with_identity_replacement(schema, "StringFormat")
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "JoinStringMulti",
                    migration=ReplacementMigration(("inputcount", "delimiter", "return_list")),
                    source_body=(
                        Input(
                            "inputcount",
                            INT,
                            default=2,
                            widget=NumberWidget(min=2, max=1000),
                        ),
                        Input("string_1", STRING, default="", pin_first=True),
                        _text("delimiter", multiline=False, default=" "),
                        Input("return_list", BOOLEAN, default=False),
                        *(
                            Input(
                                f"string_{index}",
                                STRING,
                                required=False,
                                default="",
                                pin_first=True,
                            )
                            for index in range(2, 1001)
                        ),
                        Output("string", STRING),
                    ),
                    cases=_join_string_cases(),
                ),
                ReplacementRule(
                    "SomethingToString",
                    migration=ReplacementMigration(("prefix", "suffix")),
                    source_body=(
                        Input("input", TypeExpr.wildcard()),
                        *(
                            Input(
                                name,
                                STRING,
                                required=False,
                                default="",
                                widget=StringWidget(multiline=False),
                            )
                            for name in ("prefix", "suffix")
                        ),
                        Output("STRING", STRING),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                *(
                                    ReplacementPredicate.input_connected(name)
                                    if wired
                                    else ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected(name)
                                    )
                                    for name, wired in (("prefix", prefix), ("suffix", suffix))
                                )
                            )
                            if prefix or suffix
                            else None,
                            inputs={
                                "f_string": MappingSource.constant("{a}{b}{c}"),
                                **{
                                    f"{name}:value": MappingSource.from_value(name)
                                    for name, wired in (("prefix", prefix), ("suffix", suffix))
                                    if not wired
                                },
                            },
                            nodes={
                                name: ReplacementNode.build("dinkster.utilities.primitive_string")
                                for name, wired in (("prefix", prefix), ("suffix", suffix))
                                if not wired
                            },
                            input_families={
                                "values": InputFamilyMapping.from_members(
                                    *(
                                        InputFamilyMember.build(
                                            member,
                                            inputs={"value": MappingSource.link(name)}
                                            if wired
                                            else {},
                                        )
                                        for member, name, wired in (
                                            ("a", "prefix", prefix),
                                            ("b", "input", True),
                                            ("c", "suffix", suffix),
                                        )
                                    )
                                )
                            },
                            links=tuple(
                                ReplacementLink(f"{name}:STRING", f"values.{member}")
                                for member, name, wired in (
                                    ("a", "prefix", prefix),
                                    ("c", "suffix", suffix),
                                )
                                if not wired
                            ),
                            outputs={"STRING": "STRING"},
                            warning=(
                                "Lists are written with their brackets, and values "
                                "that are not text are turned into text."
                            ),
                        )
                        for prefix, suffix in (
                            (True, True),
                            (True, False),
                            (False, True),
                            (False, False),
                        )
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, values: Members[Item], f_string: str) -> Mapping[str, object]:
        return cls.outputs(STRING=f_string.format(**values.as_dict()))


class StringConcatenate(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_concatenate",
            display_name="Concatenate Text",
            category="text",
            body=(
                _text("string_a"),
                _text("string_b"),
                _text("delimiter", multiline=False, default=""),
                Output("STRING", STRING, mirror=Formula("string_a + delimiter + string_b")),
            ),
        )
        schema = with_identity_replacement(schema, "StringConcatenate")
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "JoinStrings",
                    migration=ReplacementMigration(("delimiter",)),
                    source_body=(
                        _text("delimiter", multiline=False, default=" "),
                        Input("string1", STRING, required=False, default="", pin_first=True),
                        Input("string2", STRING, required=False, default="", pin_first=True),
                        Output("STRING", STRING),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                "string_a": MappingSource.copy("string1"),
                                "string_b": MappingSource.copy("string2"),
                                "delimiter": MappingSource.copy("delimiter"),
                            },
                            outputs={"STRING": "STRING"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, string_a: str, string_b: str, delimiter: str) -> Mapping[str, object]:
        return cls.outputs(STRING=delimiter.join((string_a, string_b)))


class StringSubstring(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_substring",
            display_name="Substring",
            category="text",
            derived={
                "slice_start": Formula("max(0, len(string) + start) if start < 0 else start"),
                "slice_end": Formula("max(0, len(string) + end) if end < 0 else end"),
            },
            body=(
                _text("string"),
                Input("start", INT),
                Input("end", INT),
                Output(
                    "STRING",
                    STRING,
                    mirror=Formula(
                        "join('', [string[offset] for offset in range(len(string))"
                        " if slice_start <= offset < slice_end])"
                    ),
                ),
            ),
        )
        return with_identity_replacement(schema, "StringSubstring")

    @classmethod
    def execute(cls, *, string: str, start: int, end: int) -> Mapping[str, object]:
        return cls.outputs(STRING=string[start:end])


class StringLength(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_length",
            display_name="Text Length",
            category="text",
            body=(
                _text("string"),
                Output("length", INT, mirror=Formula("len(string)")),
            ),
        )
        return with_identity_replacement(schema, "StringLength")

    @classmethod
    def execute(cls, *, string: str) -> Mapping[str, object]:
        return cls.outputs(length=len(string))


class CaseConverter(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.case_converter",
            display_name="Convert Text Case",
            category="text",
            tables={"ascii_characters": _ASCII_CHARACTERS},
            derived={
                "ascii_text": Formula(
                    "all([string[offset] in ascii_characters for offset in range(len(string))])"
                ),
                "first_upper": Formula(
                    "join('', [upper(string[offset]) if offset == 0 else lower(string[offset])"
                    " for offset in range(len(string))])"
                ),
                "title_text": Formula(
                    "join('', [upper(string[offset]) if offset == 0 or string[offset - 1]"
                    f" not in '{string.ascii_letters}' else lower(string[offset])"
                    " for offset in range(len(string))])"
                ),
            },
            body=(
                _text("string"),
                _combo("mode", ("UPPERCASE", "lowercase", "Capitalize", "Title Case")),
                Output(
                    "STRING",
                    STRING,
                    mirror=Formula(
                        "(upper(string) if mode == 'UPPERCASE' else lower(string)"
                        " if mode == 'lowercase' else first_upper if mode == 'Capitalize'"
                        " else title_text if mode == 'Title Case' else string)"
                        " if ascii_text else 1 / 0"
                    ),
                ),
            ),
        )
        return with_identity_replacement(schema, "CaseConverter")

    @classmethod
    def execute(cls, *, string: str, mode: str) -> Mapping[str, object]:
        if mode == "UPPERCASE":
            result = string.upper()
        elif mode == "lowercase":
            result = string.lower()
        elif mode == "Capitalize":
            result = string.capitalize()
        elif mode == "Title Case":
            result = string.title()
        else:
            result = string
        return cls.outputs(STRING=result)


class StringTrim(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_trim",
            display_name="Trim Text",
            category="text",
            tables={
                "ascii_characters": _ASCII_CHARACTERS,
                "whitespace": {character: True for character in _ASCII_WHITESPACE},
            },
            derived={
                "ascii_text": Formula(
                    "all([string[offset] in ascii_characters for offset in range(len(string))])"
                ),
                "spaces": Formula(
                    "[string[offset] in whitespace for offset in range(len(string))]"
                ),
                "first_text": Formula(
                    "position(spaces, False) if not all(spaces) else len(string)"
                ),
                "last_text": Formula(
                    "len(string) - position([spaces[len(string) - offset - 1]"
                    " for offset in range(len(string))], False) if not all(spaces) else 0"
                ),
            },
            body=(
                _text("string"),
                _combo("mode", ("Both", "Left", "Right")),
                Output(
                    "STRING",
                    STRING,
                    mirror=Formula(
                        "join('', [string[offset] for offset in range(len(string))"
                        " if (mode not in ['Both', 'Left'] or offset >= first_text)"
                        " and (mode not in ['Both', 'Right'] or offset < last_text)])"
                        " if ascii_text else 1 / 0"
                    ),
                ),
            ),
        )
        return with_identity_replacement(schema, "StringTrim")

    @classmethod
    def execute(cls, *, string: str, mode: str) -> Mapping[str, object]:
        if mode == "Both":
            result = string.strip()
        elif mode == "Left":
            result = string.lstrip()
        elif mode == "Right":
            result = string.rstrip()
        else:
            result = string
        return cls.outputs(STRING=result)


class StringReplace(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_replace",
            display_name="Replace Text",
            category="text",
            body=(
                _text("string"),
                _text("find"),
                _text("replace"),
                Output("STRING", STRING, mirror=Formula("replace(string, find, replace)")),
            ),
        )
        return with_identity_replacement(schema, "StringReplace")

    @classmethod
    def execute(cls, *, string: str, find: str, replace: str) -> Mapping[str, object]:
        return cls.outputs(STRING=string.replace(find, replace))


class StringContains(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_contains",
            display_name="Contains Text",
            category="text",
            tables={"ascii_characters": _ASCII_CHARACTERS},
            derived={
                "ascii_text": Formula(
                    "all([string[offset] in ascii_characters for offset in range(len(string))])"
                    " and all([substring[offset] in ascii_characters"
                    " for offset in range(len(substring))])"
                ),
            },
            body=(
                _text("string"),
                _text("substring"),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "case_sensitive",
                            BOOLEAN,
                            default=True,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output(
                    "contains",
                    BOOLEAN,
                    mirror=Formula(
                        "substring in string if case_sensitive"
                        " else lower(substring) in lower(string)"
                        " if ascii_text else 1 / 0"
                    ),
                ),
            ),
        )
        return with_identity_replacement(schema, "StringContains")

    @classmethod
    def execute(cls, *, string: str, substring: str, case_sensitive: bool) -> Mapping[str, object]:
        if not case_sensitive:
            string, substring = string.lower(), substring.lower()
        return cls.outputs(contains=substring in string)


class StringCompare(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.string_compare",
            display_name="Compare Text",
            category="text",
            tables={"ascii_characters": _ASCII_CHARACTERS},
            derived={
                "ascii_text": Formula(
                    "all([string_a[offset] in ascii_characters for offset in range(len(string_a))])"
                    " and all([string_b[offset] in ascii_characters"
                    " for offset in range(len(string_b))])"
                ),
                "left_text": Formula("string_a if case_sensitive else lower(string_a)"),
                "right_text": Formula("string_b if case_sensitive else lower(string_b)"),
            },
            body=(
                _text("string_a"),
                _text("string_b"),
                _combo("mode", ("Starts With", "Ends With", "Equal")),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "case_sensitive",
                            BOOLEAN,
                            default=True,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output(
                    "BOOLEAN",
                    BOOLEAN,
                    mirror=Formula(
                        "(left_text == right_text if mode == 'Equal'"
                        " else startswith(left_text, right_text) if mode == 'Starts With'"
                        " else endswith(left_text, right_text) if mode == 'Ends With' else 1 / 0)"
                        " if case_sensitive or ascii_text else 1 / 0"
                    ),
                ),
            ),
        )
        return with_identity_replacement(schema, "StringCompare")

    @classmethod
    def execute(
        cls,
        *,
        string_a: str,
        string_b: str,
        mode: str,
        case_sensitive: bool,
    ) -> Mapping[str, object]:
        a, b = (string_a, string_b) if case_sensitive else (string_a.lower(), string_b.lower())
        if mode == "Equal":
            result = a == b
        elif mode == "Starts With":
            result = a.startswith(b)
        elif mode == "Ends With":
            result = a.endswith(b)
        else:
            raise ValueError(f"Unknown comparison mode: {mode}")
        return cls.outputs(BOOLEAN=result)


class RegexMatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.regex_match",
            display_name="Match Text",
            category="text",
            body=(
                _text("string"),
                _text("regex_pattern"),
                Section("advanced", label="Advanced", collapsed=True, rows=(*_regex_inputs(),)),
                Output("matches", BOOLEAN),
            ),
        )
        return with_identity_replacement(schema, "RegexMatch")

    @classmethod
    def execute(
        cls,
        *,
        string: str,
        regex_pattern: str,
        case_insensitive: bool,
        multiline: bool,
        dotall: bool,
    ) -> Mapping[str, object]:
        try:
            result = (
                re.search(
                    regex_pattern,
                    string,
                    _regex_flags(case_insensitive, multiline, dotall),
                )
                is not None
            )
        except re.error:
            result = False
        return cls.outputs(matches=result)


class RegexExtract(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.regex_extract",
            display_name="Extract Text",
            category="text",
            body=(
                _text("string"),
                _text("regex_pattern"),
                _combo("mode", ("First Match", "All Matches", "First Group", "All Groups")),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        *_regex_inputs(),
                        Input(
                            "group_index",
                            INT,
                            default=1,
                            widget=NumberWidget(min=0, max=100),
                        ),
                    ),
                ),
                Output("STRING", STRING),
            ),
        )
        return with_identity_replacement(schema, "RegexExtract")

    @classmethod
    def execute(
        cls,
        *,
        string: str,
        regex_pattern: str,
        mode: str,
        case_insensitive: bool,
        multiline: bool,
        dotall: bool,
        group_index: int,
    ) -> Mapping[str, object]:
        flags = _regex_flags(case_insensitive, multiline, dotall)
        result = ""
        try:
            if mode == "First Match":
                match = re.search(regex_pattern, string, flags)
                result = match.group(0) if match else ""
            elif mode == "All Matches":
                matches = cast(
                    "list[str | tuple[str, ...]]", re.findall(regex_pattern, string, flags)
                )
                result = "\n".join(m[0] if isinstance(m, tuple) else m for m in matches)
            elif mode == "First Group":
                match = re.search(regex_pattern, string, flags)
                if match and len(match.groups()) >= group_index:
                    result = match.group(group_index)
            elif mode == "All Groups":
                result = "\n".join(
                    match.group(group_index)
                    for match in re.finditer(regex_pattern, string, flags)
                    if match.groups() and len(match.groups()) >= group_index
                )
        except re.error:
            result = ""
        return cls.outputs(STRING=result)


class RegexReplace(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.regex_replace",
            display_name="Replace Text (Regex)",
            category="text",
            body=(
                _text("string"),
                _text("regex_pattern"),
                _text("replace"),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        *_regex_inputs(optional=True),
                        Input(
                            "count",
                            INT,
                            required=False,
                            default=0,
                            widget=NumberWidget(min=0, max=100),
                        ),
                    ),
                ),
                Output("STRING", STRING),
            ),
        )
        return with_identity_replacement(schema, "RegexReplace")

    @classmethod
    def execute(
        cls,
        *,
        string: str,
        regex_pattern: str,
        replace: str,
        case_insensitive: bool = True,
        multiline: bool = False,
        dotall: bool = False,
        count: int = 0,
    ) -> Mapping[str, object]:
        return cls.outputs(
            STRING=re.sub(
                regex_pattern,
                replace,
                string,
                count=count,
                flags=_regex_flags(case_insensitive, multiline, dotall),
            )
        )


class JsonExtractString(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.json_extract_string",
            display_name="Extract Text from JSON",
            category="text",
            body=(
                _text("json_string"),
                _text("key", multiline=False),
                Output("STRING", STRING),
            ),
        )
        return with_identity_replacement(schema, "JsonExtractString")

    @classmethod
    def execute(cls, *, json_string: str, key: str) -> Mapping[str, object]:
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", json_string):
            try:
                data, _ = decoder.raw_decode(json_string, match.start())
            except json.JSONDecodeError:
                continue
            value = data.get(key)
            return cls.outputs(STRING="" if value is None else str(value))
        return cls.outputs(STRING="")


class ConvertToText(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        node_type = "dinkster.text.convert_to_text"
        return NodeSchema(
            node_type=node_type,
            display_name="Convert to Text",
            category="text",
            body=(
                Input(
                    "value",
                    TypeExpr.union(CORE_STRING, CORE_INT, CORE_FLOAT, CORE_BOOLEAN, JSON_TYPE),
                    accepts_list=True,
                ),
                Input("indent", INT, default=2, widget=NumberWidget(min=0, max=8)),
                Output("text", STRING),
            ),
            replacements=tuple(
                ReplacementRule(
                    from_type=source,
                    source_body=(
                        Input(name, TypeExpr.concrete(type_id)),
                        Input("indent", INT, default=2, widget=NumberWidget(min=0, max=8)),
                        Output("STRING", STRING),
                    ),
                    cases=(
                        ReplacementCase.build(
                            node_type,
                            inputs={
                                "value": MappingSource.copy(name),
                                "indent": MappingSource.copy("indent"),
                            },
                            outputs={"text": "STRING"},
                        ),
                    ),
                )
                for source, name, type_id in (
                    ("ConvertDictionaryToString", "dictionary", DICT_TYPE),
                    ("ConvertArrayToString", "array", ARRAY_TYPE),
                )
            ),
        )

    @classmethod
    def execute(cls, *, value: object, indent: int = 2) -> Mapping[str, object]:
        if isinstance(value, str):
            text = value
        elif isinstance(value, bool):
            text = "on" if value else "off"
        elif isinstance(value, int):
            text = str(value)
        elif isinstance(value, float):
            text = format(Decimal(str(value)), "f")
        else:
            text = json.dumps(value, ensure_ascii=False, indent=indent or None)
        return cls.outputs(text=text)


TEXT_NODES = (
    StringFormat,
    StringConcatenate,
    StringSubstring,
    StringLength,
    CaseConverter,
    StringTrim,
    StringReplace,
    StringContains,
    StringCompare,
    RegexMatch,
    RegexExtract,
    RegexReplace,
    JsonExtractString,
    ConvertToText,
)
