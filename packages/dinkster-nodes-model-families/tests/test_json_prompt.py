from dinkster_api.v1 import Record, Region, RegionItem, Regions
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral
from dinkster_inference_wire import register_inference_types
from dinkster_media.image.bounding_boxes import CreateBoundingBoxes
from dinkster_model_families.misc_models.json_prompt import BuildJsonPromptIdeogram
from dinkster_schema import build_node_types, build_schemas
from dinkster_utilities.list_utilities import CreateList
from dinkster_utilities.primitive import Primitive
from dinkster_values import TypeRegistry, register_core_types, register_region_type
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def test_json_prompt_accepts_colors_from_create_list() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_inference_types(registry)
        register_region_type(registry)
        nodes = [Primitive, CreateList, CreateBoundingBoxes, BuildJsonPromptIdeogram]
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
                "boxes": GraphNode(
                    "dinkster.image.create_bounding_boxes",
                    {"size.width": 400, "size.height": 200},
                    slot_variants={"size": "typed"},
                ),
                "prompt": GraphNode(
                    "dinkster.misc.models.build_json_prompt_ideogram",
                    {
                        "regions": Link("boxes", "regions"),
                        "color_palette": Link("palette", "list"),
                    },
                    slot_variants={"style": "photo"},
                ),
            }
        )
        result = await engine.run(graph, ["prompt"])
        prompt = result.outputs["prompt"]["prompt"].resolve()
        assert prompt["style_description"]["color_palette"] == ["#AB12CD", "#00EF45"]

    run_scenario(scenario())


def test_json_prompt_photo_preserves_text_elements_and_palette_order() -> None:
    regions = Regions(
        (
            (
                RegionItem(
                    Region(100, 20, 200, 140),
                    "Sign",
                    properties={"text": "Hello", "colors": ["#ff0000", "#aabbcc"]},
                ),
            ),
        ),
        (200, 400),
    )
    palette = {"second": "#ab12cd", "first": "#00ef45", "empty": "", "number": 7}
    result = BuildJsonPromptIdeogram.execute(
        regions=regions,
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
        "compositional_deconstruction": {
            "background": "studio",
            "elements": [
                {
                    "type": "text",
                    "bbox": [100, 250, 800, 750],
                    "text": "Hello",
                    "desc": "Sign",
                    "color_palette": ["#FF0000", "#AABBCC"],
                }
            ],
        },
    }
    assert palette == {"second": "#ab12cd", "first": "#00ef45", "empty": "", "number": 7}


def test_json_prompt_none_omits_style_and_blank_description() -> None:
    assert BuildJsonPromptIdeogram.execute(
        regions=Regions(((),), (200, 400)),
        style=Record("none", {}),
        high_level_description=" \n ",
        color_palette=["#abcdef"],
    )["prompt"] == {"compositional_deconstruction": {"background": "", "elements": []}}


def test_json_prompt_art_style_omits_empty_palette_and_photo() -> None:
    assert BuildJsonPromptIdeogram.execute(
        regions=Regions(((),), (200, 400)),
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
