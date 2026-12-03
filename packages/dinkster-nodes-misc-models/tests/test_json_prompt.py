from dinkster_api.v1 import Record
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral
from dinkster_misc_models.json_prompt import BuildJsonPromptIdeogram
from dinkster_schema import build_node_types, build_schemas
from dinkster_utilities.list_utilities import CreateList
from dinkster_utilities.primitive import Primitive
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def test_json_prompt_accepts_colors_from_create_list() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        registry.register("COLOR")
        nodes = [Primitive, CreateList, BuildJsonPromptIdeogram]
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                "first": GraphNode(
                    "dinkster.utilities.primitive", {"value": TypedLiteral("COLOR", "#ab12cd")}
                ),
                "second": GraphNode(
                    "dinkster.utilities.primitive", {"value": TypedLiteral("COLOR", "#00ef45")}
                ),
                "palette": GraphNode(
                    "dinkster.utilities.create_list",
                    {
                        "inputs.input0": Link("first", "value"),
                        "inputs.input1": Link("second", "value"),
                    },
                ),
                "prompt": GraphNode(
                    "dinkster.misc.models.build_json_prompt_ideogram",
                    {"element": [], "color_palette": Link("palette", "list")},
                    slot_variants={"style": "photo"},
                ),
            }
        )
        result = await engine.run(graph, ["prompt"])
        prompt = result.outputs["prompt"]["prompt"].resolve()
        assert prompt["style_description"]["color_palette"] == ["#AB12CD", "#00EF45"]

    run_scenario(scenario())


def test_json_prompt_photo_preserves_text_elements_and_palette_order() -> None:
    elements = [{"description": "subject", "x": 0.25}]
    palette = {"second": "#ab12cd", "first": "#00ef45", "empty": "", "number": 7}
    result = BuildJsonPromptIdeogram.execute(
        element=elements,
        style=Record("photo", {"photo": "35mm"}),
        high_level_description="  portrait  ",
        background="studio",
        aesthetics="muted",
        lighting="side",
        medium="photograph",
        color_palette=palette,
    )["prompt"]
    assert result == {
        "high_level_description": "  portrait  ",
        "style_description": {
            "aesthetics": "muted",
            "lighting": "side",
            "photo": "35mm",
            "medium": "photograph",
            "color_palette": ["#AB12CD", "#00EF45"],
        },
        "compositional_deconstruction": {"background": "studio", "elements": elements},
    }
    assert palette == {"second": "#ab12cd", "first": "#00ef45", "empty": "", "number": 7}
    assert elements == [{"description": "subject", "x": 0.25}]


def test_json_prompt_none_omits_style_and_blank_description() -> None:
    assert BuildJsonPromptIdeogram.execute(
        element="not an array",
        style=Record("none", {}),
        high_level_description=" \n ",
        color_palette=["#abcdef"],
    )["prompt"] == {"compositional_deconstruction": {"background": "", "elements": []}}


def test_json_prompt_art_style_omits_empty_palette_and_photo() -> None:
    assert BuildJsonPromptIdeogram.execute(
        element=[],
        style=Record("art_style", {"art_style": "watercolor"}),
        medium="painting",
    )["prompt"] == {
        "style_description": {
            "aesthetics": "",
            "lighting": "",
            "medium": "painting",
            "art_style": "watercolor",
        },
        "compositional_deconstruction": {"background": "", "elements": []},
    }
