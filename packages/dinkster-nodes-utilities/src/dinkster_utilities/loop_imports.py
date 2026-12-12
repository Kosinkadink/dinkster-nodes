"""ComfyUI loop imports use the native Repeat frame and ordinary value nodes."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    MASK_TYPE,
    BooleanWidget,
    Choice,
    Group,
    Input,
    NodeSchema,
    Numbered,
    NumberWidget,
    Option,
    Output,
    RepeatReplacementRule,
    Section,
    TypeExpr,
    Use,
    schema_to_wire,
)


def _copy(node: str, input: str) -> dict[str, object]:
    return {"kind": "copy", "node": node, "input": input}


def _output(node: str, output: str) -> dict[str, object]:
    return {"kind": "output", "node": node, "output": output}


def _equals(node: str, input: str, value: object) -> dict[str, object]:
    return {"kind": "valueEquals", "node": node, "input": input, "value": value}


def _connected(node: str, input: str) -> dict[str, object]:
    return {"kind": "inputConnected", "node": node, "input": input}


def _not(predicate: dict[str, object]) -> dict[str, object]:
    return {"kind": "not", "of": predicate}


def _math(scope: str, expression: str, **inputs: object) -> dict[str, object]:
    return {
        "type": "dinkster.utilities.math_expression",
        "scope": scope,
        "values": {"expression": expression},
        "inputs": {f"values.{name}": value for name, value in inputs.items()},
    }


def _case(mode: str, *, raw_index: bool, accumulate: bool, carried: bool) -> dict[str, Any]:
    conditions = [_equals("open", "mode", mode), _equals("close", "accumulate", accumulate)]
    conditions.append(
        _connected("close", "next_iteration_value")
        if carried
        else _not(_connected("close", "next_iteration_value"))
    )
    if mode == "List":
        count = None
    elif mode == "simple":
        count = _math("outside", "max(0, a)", a=_output("rounds", "INT"))
    elif raw_index:
        conditions.extend(
            [
                _not(_connected("open", "mode.start_iteration_index")),
                _not(_connected("open", "mode.step")),
                _equals("open", "mode.start_iteration_index", 0),
                _equals("open", "mode.step", 1),
            ]
        )
        count = _math("outside", "max(0, a)", a=_output("rounds", "INT"))
    else:
        count = _math(
            "outside",
            "max(0, (b - a + c - (1 if c > 0 else -1)) // c)",
            a=_output("start", "INT"),
            b=_output("stop", "INT"),
            c=_output("step", "INT"),
        )
    nodes = {
        "first": _math("body", "a == 0", a=_output("$index", "index")),
        "result": {
            "type": "dinkster.utilities.create_list",
            "scope": "body",
            "inputs": {"inputs.input0": _copy("close", "output_value")},
        },
    }
    opening = [
        {"target": {"node": "open", "output": name}, "source": {"node": helper, "output": "BOOL"}}
        for name, helper in (("is_first", "first"),)
    ]
    recipe: dict[str, Any] = {
        "openOutputs": opening,
        "outputs": [
            {
                "id": "result",
                "source": {"node": "result", "output": "list"},
                "mode": "flatten",
                "target": {"node": "close", "output": "outputs"},
            }
        ],
    }
    if count is not None:
        nodes["count"] = count
        recipe["count"] = _output("count", "INT")
    else:
        nodes["count"] = {
            "type": "dinkster.utilities.list_length",
            "scope": "outside",
            "inputs": {"list": _copy("open", "mode.list")},
        }
        recipe["elements"] = [
            {
                "id": "item",
                "source": _copy("open", "mode.list"),
                "current": {"node": "open", "output": "list_item"},
            }
        ]
    nodes["last"] = _math(
        "body",
        "a == b - 1",
        a=_output("$index", "index"),
        b=_output("count", "length" if mode == "List" else "INT"),
    )
    opening.append(
        {
            "target": {"node": "open", "output": "is_last"},
            "source": {"node": "last", "output": "BOOL"},
        }
    )
    if mode == "List":
        nodes["position"] = _math("body", "a", a=_output("$index", "index"))
    elif raw_index:
        nodes["rounds"] = {
            "type": "dinkster.utilities.primitive_int",
            "scope": "outside",
            "inputs": {
                "value": _copy(
                    "open", "mode.num_iterations" if mode == "simple" else "mode.max_iteration"
                )
            },
        }
        nodes["position"] = _math("body", "a", a=_output("$index", "index"))
    else:
        for name, input in (
            ("start", "mode.start_iteration_index"),
            ("stop", "mode.max_iteration"),
            ("step", "mode.step"),
        ):
            nodes[name] = {
                "type": "dinkster.utilities.primitive_int",
                "scope": "outside",
                "inputs": {"value": _copy("open", input)},
            }
        nodes["position"] = _math(
            "body",
            "a + b * c",
            a=_output("start", "INT"),
            b=_output("$index", "index"),
            c=_output("step", "INT"),
        )
    opening.append(
        {
            "target": {"node": "open", "output": "iteration_index"},
            "source": {"node": "position", "output": "INT"},
        }
    )
    if carried:
        recipe["state"] = [
            {
                "id": "carried",
                "initial": _copy("open", "initial_iteration_value"),
                "current": {"node": "open", "output": "current_iteration_value"},
                "next": {"node": "close", "input": "next_iteration_value"},
            }
        ]
    else:
        nodes["initial"] = {
            "type": "dinkster.utilities.primitive",
            "scope": "body",
            "inputs": {"value": _copy("open", "initial_iteration_value")},
        }
        opening.append(
            {
                "target": {"node": "open", "output": "current_iteration_value"},
                "source": {"node": "initial", "output": "value"},
            }
        )
    if not accumulate:
        nodes["final"] = {
            "type": "dinkster.utilities.or_else",
            "scope": "outside",
            "values": {"values.2": []},
        }
        recipe["outputs"][0]["mode"] = "last"
        del recipe["outputs"][0]["target"]
        recipe["closeOutputs"] = [
            {
                "target": {"node": "close", "output": "outputs"},
                "source": {"node": "final", "output": "value"},
            }
        ]
    case: dict[str, Any] = {
        "when": {"kind": "all", "of": conditions},
        "repeat": recipe,
        "nodes": nodes,
    }
    if not accumulate:
        case["links"] = [
            {
                "from": {"node": "$repeat", "output": "result"},
                "to": {"node": "final", "input": "values.1"},
            }
        ]
    return case


def comfy_loop_import() -> RepeatReplacementRule:
    """Keep the historical interface independent of an installed loop implementation."""
    integer = TypeExpr.concrete(CORE_INT)
    boolean = TypeExpr.concrete(CORE_BOOLEAN)
    item = TypeExpr.variable("list_item")
    carried = TypeExpr.variable("carried_value")
    output = TypeExpr.variable("output_value")
    opening = NodeSchema(
        "StartLoop",
        body=(
            Choice(
                "mode",
                options=(
                    Option(
                        "simple",
                        rows=(
                            Input("num_iterations", integer, default=4, widget=NumberWidget(min=0)),
                        ),
                    ),
                    Option(
                        "For",
                        rows=(
                            Input("start_iteration_index", integer, default=0),
                            Input(
                                "max_iteration",
                                integer,
                                default=4,
                                widget=NumberWidget(max=0xFFFFFFFFFFFFFFFF),
                            ),
                            Input("step", integer, default=1, widget=NumberWidget(min=1)),
                        ),
                    ),
                    Option("List", rows=(Input("list", TypeExpr.list_of(item)),)),
                ),
            ),
            Input("parent_iteration", integer, required=False, pin_first=True),
            Input("initial_iteration_value", carried, required=False),
            Section(
                "advanced",
                label="Advanced",
                collapsed=True,
                rows=(
                    Input(
                        "cache_iterations",
                        boolean,
                        default=False,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                ),
            ),
            Output("iteration_index", integer, optional=True),
            Output("is_first", boolean),
            Output("is_last", boolean),
            Output("list_item", item, optional=True),
            Output("current_iteration_value", carried, optional=True),
        ),
    )
    closing = NodeSchema(
        "EndLoop",
        body=(
            Input("output_value", output, required=False),
            Input("next_iteration_value", carried, required=False),
            Input(
                "accumulate",
                boolean,
                default=False,
                widget=BooleanWidget(label_on="on", label_off="off"),
            ),
            Group(
                "terminations",
                value=Input("termination", TypeExpr.wildcard(), required=False),
                max_members=50,
                keys=Numbered("termination", start=0),
            ),
            Output("outputs", TypeExpr.list_of(output), optional=True),
        ),
    )
    cases: list[dict[str, Any]] = [
        {
            "when": _connected("close", "accumulate"),
            "unsupported": "This loop changes whether it collects results while it runs.",
        },
        {
            "when": {
                "kind": "any",
                "of": [_connected("close", f"terminations.termination{i}") for i in range(50)],
            },
            "unsupported": (
                "This loop asks for extra values every round. Repeat cannot keep that request yet."
            ),
        },
    ]
    for mode, raw_index in (("simple", True), ("For", True), ("For", False), ("List", True)):
        for accumulate in (True, False):
            for carried in (True, False):
                cases.append(
                    _case(mode, raw_index=raw_index, accumulate=accumulate, carried=carried)
                )
    cases.append(
        {"unsupported": "These loop settings cannot be imported as Repeat. The nodes were kept."}
    )
    return RepeatReplacementRule(
        {
            "kind": "repeat",
            "from": "EndLoop",
            "open": "StartLoop",
            "pairing": {"kind": "dataflow"},
            "sourceBody": cast("list[object]", schema_to_wire(closing)["body"]),
            "openBody": cast("list[object]", schema_to_wire(opening)["body"]),
            "cases": cases,
        }
    )


def tensor_loop_import() -> RepeatReplacementRule:
    integer = TypeExpr.concrete(CORE_INT)
    boolean = TypeExpr.concrete(CORE_BOOLEAN)
    data = TypeExpr.variable("data", (IMAGE_TYPE, MASK_TYPE, LATENT_TYPE))
    flow = TypeExpr.wildcard()
    opening = NodeSchema(
        "TensorLoopOpen",
        body=(
            Choice(
                "mode",
                options=(
                    Option("iterations", rows=(Input("iterations", integer, default=4),)),
                    Option("total_frames", rows=(Input("total_frames", integer, default=100),)),
                ),
            ),
            Input("initial_value", data, required=False),
            Output("flow_control", flow),
            Output("previous_value", data),
            Output("accumulated_count", integer),
            Output("current_iteration", integer),
        ),
    )
    closing = NodeSchema(
        "TensorLoopClose",
        body=(
            Input("flow_control", flow),
            Input("processed", data),
            Input("accumulate", boolean, default=True),
            Choice(
                "overlap",
                options=(
                    Option("disabled"),
                    *(
                        Option(name, rows=(Use("overlap_frames"),))
                        for name in ("start", "end", "fade_linear", "fade_smooth")
                    ),
                ),
                shared=(Input("overlap_frames", integer, default=8),),
            ),
            Input("stop", boolean, required=False, default=False, pin_first=True),
            Output("output", data),
        ),
    )
    wire: dict[str, Any] = {
        "kind": "repeat",
        "from": "TensorLoopClose",
        "open": "TensorLoopOpen",
        "pairing": {"kind": "link", "input": "flow_control", "output": "flow_control"},
        "sourceBody": schema_to_wire(closing)["body"],
        "openBody": schema_to_wire(opening)["body"],
        "cases": [
            {
                "when": {
                    "kind": "all",
                    "of": [
                        _equals("open", "mode", "iterations"),
                        _equals("close", "accumulate", False),
                        _not(_connected("close", "accumulate")),
                        _not(_connected("close", "stop")),
                    ],
                },
                "repeat": {
                    "count": _copy("open", "mode.iterations"),
                    "state": [
                        {
                            "id": "previous",
                            "initial": _copy("open", "initial_value"),
                            "current": {"node": "open", "output": "previous_value"},
                            "next": {"node": "close", "input": "processed"},
                        }
                    ],
                    "openOutputs": [
                        {
                            "target": {"node": "open", "output": name},
                            "source": {"node": helper, "output": "INT"},
                        }
                        for name, helper in (
                            ("current_iteration", "iteration"),
                            ("accumulated_count", "accumulated"),
                        )
                    ],
                    "outputs": [
                        {
                            "id": "result",
                            "source": {"node": "close", "input": "processed"},
                            "mode": "state",
                            "statePort": "previous",
                            "target": {"node": "close", "output": "output"},
                        }
                    ],
                },
                "nodes": {
                    "iteration": _math("body", "a + 1", a=_output("$index", "index")),
                    "accumulated": {
                        "type": "dinkster.utilities.primitive_int",
                        "scope": "body",
                        "values": {"value": 0},
                    },
                },
            },
            {
                "unsupported": (
                    "These loop settings cannot be imported as Repeat. The nodes were kept."
                )
            },
        ],
    }
    cases = wire["cases"]
    base = cases.pop(0)
    for mode in ("iterations", "total_frames"):
        for wired_stop in (False, True):
            case = deepcopy(base)
            case["when"]["of"] = [
                _equals("open", "mode", mode),
                _equals("close", "accumulate", False),
                _not(_connected("close", "accumulate")),
                _connected("close", "stop") if wired_stop else _not(_connected("close", "stop")),
            ]
            case["nodes"]["rounds"] = {
                "type": "dinkster.utilities.primitive_int",
                "scope": "outside",
                "inputs": {"value": _copy("open", f"mode.{mode}")},
            }
            source = _output("rounds", "INT")
            expression = "a if a >= 0 else 1" if mode == "iterations" else "1 if a != 0 else 0"
            case["nodes"]["count"] = _math("outside", expression, a=source)
            case["repeat"]["count"] = _output("count", "INT")
            if wired_stop:
                case["nodes"]["limit"] = _math("outside", "max(1, a)", a=_output("count", "INT"))
                case["repeat"]["count"] = _output("limit", "INT")
                case["nodes"]["stop"] = {
                    "type": "dinkster.utilities.primitive_boolean",
                    "scope": "body",
                    "inputs": {"value": _copy("close", "stop")},
                }
                case["repeat"]["until"] = "stopped"
                case["repeat"]["outputs"].append(
                    {
                        "id": "stopped",
                        "source": {"node": "stop", "output": "BOOLEAN"},
                        "mode": "last",
                    }
                )
                del case["repeat"]["outputs"][0]["target"]
                case["nodes"]["enabled"] = _math("outside", "a != 0", a=source)
                case["nodes"]["final"] = {
                    "type": "dinkster.utilities.switch",
                    "scope": "outside",
                    "inputs": {
                        "pick": _output("enabled", "BOOL"),
                        "branch.branch1": _copy("open", "initial_value"),
                    },
                }
                case["links"] = [
                    {
                        "from": {"node": "$repeat", "output": "result"},
                        "to": {"node": "final", "input": "branch.branch2"},
                    }
                ]
                case["repeat"]["closeOutputs"] = [
                    {
                        "target": {"node": "close", "output": "output"},
                        "source": {"node": "final", "output": "value"},
                    }
                ]
            cases.insert(-1, case)
    collecting = [
        _equals("close", "accumulate", True),
        _not(_connected("close", "accumulate")),
    ]
    iterations = [_equals("open", "mode", "iterations"), *collecting]
    known_types = [
        {"kind": "inputTypeIs", "node": "close", "input": "processed", "type": kind}
        for kind in (IMAGE_TYPE, MASK_TYPE, LATENT_TYPE)
    ]
    cases.insert(
        1,
        {
            **base,
            "when": {
                "kind": "all",
                "of": [
                    *iterations,
                    _not(_connected("open", "mode.iterations")),
                    _equals("open", "mode.iterations", 0),
                ],
            },
        },
    )
    for mode, wired_count, wired_stop, kind in product(
        ("iterations", "total_frames"), (False, True), (False, True), range(3)
    ):
        count_input = f"mode.{mode}"
        total_frames = mode == "total_frames"
        conditions = [
            _equals("open", "mode", mode),
            *collecting,
            known_types[kind],
            _equals("close", "overlap", "disabled"),
            _connected("close", "stop") if wired_stop else _not(_connected("close", "stop")),
        ]
        conditions.append(
            _connected("open", count_input)
            if wired_count
            else _not(_connected("open", count_input))
        )
        if not wired_count and not total_frames:
            conditions.append(_not(_equals("open", count_input, 0)))
        recipe: dict[str, Any] = {
            **base["repeat"],
            "state": [
                *base["repeat"]["state"],
                {
                    "id": "collected",
                    "initial": {"kind": "constant", "value": 0},
                    "current": {"node": "open", "output": "accumulated_count"},
                    "next": {"node": "next_count", "output": "INT"},
                },
            ],
            "openOutputs": [base["repeat"]["openOutputs"][0]],
            "outputs": [
                {
                    "id": "chunks",
                    "source": {"node": "close", "input": "processed"},
                    "mode": "gather",
                },
                {
                    "id": "collected_result",
                    "source": {"node": "next_count", "output": "INT"},
                    "mode": "state",
                    "statePort": "collected",
                },
            ],
            "closeOutputs": [
                {
                    "target": {"node": "close", "output": "output"},
                    "source": {
                        "node": "final" if wired_count or total_frames else "seed_behavior",
                        "output": "value" if wired_count or total_frames else "LATENT",
                    },
                }
            ],
        }
        nodes: dict[str, Any] = {
            "iteration": base["nodes"]["iteration"],
            "info": {
                "type": "dinkster.latent.get_latent_size",
                "scope": "body",
                "inputs": {"latent": _copy("close", "processed")},
            },
            "frames": {
                "type": "dinkster.utilities.switch",
                "scope": "body",
                "inputs": {
                    "pick": _output("info", "is_video"),
                    "branch.branch1": _output("info", "batch_size"),
                    "branch.branch2": _output("info", "frames"),
                },
            },
            "next_count": _math("body", "a + b", b=_output("frames", "value")),
            "join": {
                "type": "dinkster.latent.batch_latents",
                "scope": "outside",
                "values": {"video_latents": "join_end_to_end", "if_sizes_differ": "stop"},
            },
            # Clear explicit indices too: KJ retains only the first chunk's indices,
            # which can make ComfyUI sampling fail after picture-batch accumulation.
            "seed_behavior": {
                "type": "dinkster.latent.latent_batch_seed_behavior",
                "scope": "outside",
                "values": {"seed_behavior": "random"},
                "inputs": {
                    "samples": _output("limited", "value")
                    if total_frames
                    else _output("join", "LATENT"),
                },
            },
        }
        links: list[dict[str, Any]] = [
            {
                "from": {"node": "open", "output": "accumulated_count"},
                "to": {"node": "next_count", "input": "values.a"},
            },
            {
                "from": {"node": "$repeat", "output": "chunks"},
                "to": {"node": "join", "input": "latents.latent0"},
            },
        ]
        if wired_count:
            count = _copy("open", count_input)
        else:
            nodes["rounds"] = {
                "type": "dinkster.utilities.primitive_int",
                "scope": "outside",
                "inputs": {"value": _copy("open", count_input)},
            }
            count = _output("rounds", "INT")
        nodes["count"] = _math("outside", "max(1, a)", a=count)
        recipe["count"] = _output("count", "INT")
        if wired_count or total_frames:
            nodes["enabled"] = _math("outside", "a != 0", a=count)
            nodes["final"] = {
                "type": "dinkster.utilities.switch",
                "scope": "outside",
                "inputs": {
                    "pick": _output("enabled", "BOOL"),
                    "branch.branch1": _copy("open", "initial_value"),
                    "branch.branch2": _output("seed_behavior", "LATENT"),
                },
            }
        if wired_stop:
            nodes["stop"] = {
                "type": "dinkster.utilities.primitive_boolean",
                "scope": "body",
                "inputs": {"value": _copy("close", "stop")},
            }
            recipe["until"] = "stopped"
            recipe["outputs"].append(
                {
                    "id": "stopped",
                    "source": {"node": "stop", "output": "BOOLEAN"},
                    "mode": "last",
                }
            )
        if total_frames:
            nodes["done"] = _math(
                "body",
                "b >= a or b <= c or d" if wired_stop else "b >= a or b <= c",
                a=count,
                b=_output("next_count", "INT"),
                **({"d": _output("stop", "BOOLEAN")} if wired_stop else {}),
            )
            links.append(
                {
                    "from": {"node": "open", "output": "accumulated_count"},
                    "to": {"node": "done", "input": "values.c"},
                }
            )
            if wired_stop:
                recipe["outputs"].pop()
            recipe["until"] = "stopped"
            recipe["outputs"].append(
                {
                    "id": "stopped",
                    "source": {"node": "done", "output": "BOOL"},
                    "mode": "last",
                }
            )
            nodes["joined_info"] = {
                "type": "dinkster.latent.get_latent_size",
                "scope": "outside",
                "inputs": {"latent": _output("join", "LATENT")},
            }
            nodes["video_prefix"] = {
                "type": "dinkster.latent.latent_cut",
                "scope": "outside",
                "values": {"dim": "t", "index": 0},
                "inputs": {"samples": _output("join", "LATENT"), "amount": count},
            }
            nodes["picture_prefix"] = {
                "type": "dinkster.latent.pick_from_latent_batch",
                "scope": "outside",
                "values": {"pick": "range", "pick.start": 0},
                "inputs": {"samples": _output("join", "LATENT"), "pick.count": count},
            }
            nodes["prefix"] = {
                "type": "dinkster.utilities.switch",
                "scope": "outside",
                "inputs": {
                    "pick": _output("joined_info", "is_video"),
                    "branch.branch1": _output("picture_prefix", "LATENT"),
                    "branch.branch2": _output("video_prefix", "LATENT"),
                },
            }
            nodes["joined_frames"] = {
                "type": "dinkster.utilities.switch",
                "scope": "outside",
                "inputs": {
                    "pick": _output("joined_info", "is_video"),
                    "branch.branch1": _output("joined_info", "batch_size"),
                    "branch.branch2": _output("joined_info", "frames"),
                },
            }
            nodes["needs_prefix"] = _math(
                "outside", "a > 0 and a < b", a=count, b=_output("joined_frames", "value")
            )
            nodes["limited"] = {
                "type": "dinkster.utilities.switch",
                "scope": "outside",
                "inputs": {
                    "pick": _output("needs_prefix", "BOOL"),
                    "branch.branch1": _output("join", "LATENT"),
                    "branch.branch2": _output("prefix", "value"),
                },
            }
        if kind != 2:
            nodes["info"] = {
                "type": "dinkster.image.info",
                "scope": "body",
                "inputs": {"image": _copy("close", "processed")},
            }
            del nodes["frames"]
            nodes["next_count"]["inputs"]["values.b"] = _output("info", "count")
            nodes["join"] = {
                "type": "dinkster.image.list_to_batch",
                "scope": "outside",
                "values": {"if_sizes_differ": "stop"},
            }
            links[1]["to"]["input"] = "list"
            del nodes["seed_behavior"]
            result = _output("limited", "value") if total_frames else _output("join", "batch")
            if wired_count or total_frames:
                cast(dict[str, Any], nodes["final"])["inputs"]["branch.branch2"] = result
            else:
                recipe["closeOutputs"][0]["source"] = {"node": "join", "output": "batch"}
            if total_frames:
                nodes["joined_info"] = {
                    "type": "dinkster.image.info",
                    "scope": "outside",
                    "inputs": {"image": _output("join", "batch")},
                }
                del nodes["video_prefix"], nodes["picture_prefix"], nodes["joined_frames"]
                nodes["prefix"] = {
                    "type": "dinkster.image.pick_from_batch",
                    "scope": "outside",
                    "values": {
                        "pick": "range",
                        "pick.start": 0,
                        "stop_if_empty": False,
                        "stop_if_missing": False,
                    },
                    "inputs": {"batch": _output("join", "batch"), "pick.count": count},
                }
                nodes["needs_prefix"] = _math(
                    "outside", "a > 0 and a < b", a=count, b=_output("joined_info", "count")
                )
                nodes["limited"] = {
                    "type": "dinkster.utilities.switch",
                    "scope": "outside",
                    "inputs": {
                        "pick": _output("needs_prefix", "BOOL"),
                        "branch.branch1": _output("join", "batch"),
                        "branch.branch2": _output("prefix", "batch"),
                    },
                }
        cases.insert(
            -1,
            {
                "when": {"kind": "all", "of": conditions},
                "repeat": recipe,
                "nodes": nodes,
                "links": links,
            },
        )
    for kind, predicate in zip(("pictures", "masks"), known_types[:2], strict=True):
        cases.insert(
            -1,
            {
                "when": {"kind": "all", "of": [*collecting, predicate]},
                "unsupported": (
                    f"This loop collects {kind} with overlap, which cannot yet be joined. "
                    "Its nodes were kept."
                ),
            },
        )
    cases.insert(
        -1,
        {
            "when": {"kind": "all", "of": [*collecting, _not({"kind": "any", "of": known_types})]},
            "unsupported": (
                "This loop collects a value whose kind is not known, so its results "
                "cannot be joined. Its nodes were kept."
            ),
        },
    )
    cases[0:0] = [
        {
            "when": _equals("close", "overlap", mode),
            "unsupported": (
                f"The {mode} overlap mode cannot be reproduced exactly with the available "
                "batch operations. Its nodes and wires were kept."
            ),
        }
        for mode in ("start", "end", "fade_linear", "fade_smooth")
    ]
    return RepeatReplacementRule(wire)
