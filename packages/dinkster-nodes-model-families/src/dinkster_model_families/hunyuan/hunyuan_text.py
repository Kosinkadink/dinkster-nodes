from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CLIP_TYPE,
    CLIP_VISION_OUTPUT_TYPE,
    CONDITIONING_TYPE,
    CORE_INT,
    CORE_STRING,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    StringWidget,
    TypeExpr,
    materialize_clip_vision_output,
    with_identity_replacement,
)
from dinkster_pack_helpers.prompt_widget import EMBEDDING_PROMPT

_PROMPT_TEMPLATE_ENCODE_VIDEO_I2V = (
    "<|start_header_id|>system<|end_header_id|>\n\n<image>\n"
    "Describe the video by detailing the following aspects according to the reference image: "
    "1. The main content and theme of the video."
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects."
    "3. Actions, events, behaviors temporal relationships, "
    "physical movement changes of the objects."
    "4. background environment, light, style and atmosphere."
    "5. camera angles, movements, and transitions used in the video:<|eot_id|>\n\n"
    "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)


class CLIPTextEncodeHunyuanDiT(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.hunyuan.clip_text_encode_hunyuan_di_t",
            display_name="CLIP Text Encode (Hunyuan Image)",
            category="model/conditioning/hunyuan image",
            body=(
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input(
                    "bert",
                    TypeExpr.concrete(CORE_STRING),
                    widget=StringWidget(multiline=True, dynamic_prompts=True),
                ),
                Input(
                    "mt5xl",
                    TypeExpr.concrete(CORE_STRING),
                    widget=StringWidget(multiline=True, dynamic_prompts=True),
                ),
                Output("CONDITIONING", TypeExpr.concrete(CONDITIONING_TYPE)),
            ),
        )
        return with_identity_replacement(schema, "CLIPTextEncodeHunyuanDiT")

    @classmethod
    def execute(cls, *, clip: Any, bert: str, mt5xl: str) -> Mapping[str, object]:
        tokens = clip.tokenize(bert)
        tokens["mt5xl"] = clip.tokenize(mt5xl)["mt5xl"]
        return cls.outputs(CONDITIONING=clip.encode_from_tokens_scheduled(tokens))


class TextEncodeHunyuanVideo_ImageToVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.hunyuan.text_encode_hunyuan_video_image_to_video",
            category="model/conditioning/hunyuan video",
            body=(
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input("clip_vision_output", TypeExpr.concrete(CLIP_VISION_OUTPUT_TYPE)),
                Input(
                    "prompt",
                    TypeExpr.concrete(CORE_STRING),
                    widget=EMBEDDING_PROMPT,
                ),
                Section(
                    "advanced",
                    label="Image Interleaving",
                    collapsed=True,
                    rows=(
                        Input(
                            "image_interleave",
                            TypeExpr.concrete(CORE_INT),
                            default=2,
                            widget=NumberWidget(min=1, max=512),
                            tooltip=(
                                "How much the image influences things vs the text prompt. "
                                "Higher number means more influence from the text prompt."
                            ),
                        ),
                    ),
                ),
                Output("CONDITIONING", TypeExpr.concrete(CONDITIONING_TYPE)),
            ),
            display_name="Text Encode Hunyuan Video Image to Video",
        )
        return with_identity_replacement(schema, "TextEncodeHunyuanVideo_ImageToVideo")

    @classmethod
    def execute(
        cls, *, clip: Any, clip_vision_output: object, prompt: str, image_interleave: int = 2
    ) -> Mapping[str, object]:
        vision = materialize_clip_vision_output(clip_vision_output)
        tokens = clip.tokenize(
            prompt,
            llama_template=_PROMPT_TEMPLATE_ENCODE_VIDEO_I2V,
            image_embeds=vision.mm_projected,
            image_interleave=image_interleave,
        )
        return cls.outputs(CONDITIONING=clip.encode_from_tokens_scheduled(tokens))
