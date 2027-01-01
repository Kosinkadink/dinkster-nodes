"""Text generation through the loaded text encoder's native generation API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    Output,
    Record,
    ReplacementRule,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.text_generation import generate_prompt, text_generation_inputs

from .model_state import MODEL_STATE_TYPE


class TextGenerate(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.llm.text_generate",
            display_name="Generate Text",
            category="text",
            search_terms=("LLM", "gemma"),
            body=(
                *text_generation_inputs(seed=True),
                Input("model_state", TypeExpr.concrete(MODEL_STATE_TYPE), required=False),
                Output("generated_text", _STRING),
                Output("thinking", _STRING, label="thinking"),
                Output("model_state", TypeExpr.concrete(MODEL_STATE_TYPE)),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "TextGenerate")

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        prompt: str,
        max_length: int,
        sampling_mode: Record,
        image: object = None,
        thinking: bool = False,
        use_default_template: bool = True,
        video: object = None,
        audio: object = None,
        mtp: str = "auto",
        system_prompt: str = "",
        model_state: Any = None,
    ) -> Mapping[str, object]:
        return TextGenerateV2.execute(
            clip=clip,
            prompt=prompt,
            max_length=max_length,
            sampling_mode=sampling_mode,
            image=image,
            thinking=thinking,
            use_default_template=use_default_template,
            video=video,
            audio=audio,
            mtp=mtp,
            system_prompt=system_prompt,
            model_state=model_state,
        )


class TextGenerateV2(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        parent = TextGenerate.define_schema()
        media = {"image": ("images", 50), "video": ("videos", 100), "audio": ("audios", 100)}
        body = tuple(
            Group(
                media[row.id][0],
                label="Audio" if row.id == "audio" else "",
                value=replace(row, id=row.id, required=False),
                min_members=0,
                max_members=media[row.id][1],
                keys=Numbered(row.id, start=1),
                reorderable=True,
                add_label=f"Add {row.id}",
            )
            if isinstance(row, Input) and row.id in media
            else row
            for row in parent.body
        )
        declared = with_identity_replacement(
            replace(
                parent,
                node_type="dinkster.llm.text_generate_v2",
                display_name="Generate Text with Media",
                body=body,
                replacements=(),
            ),
            "TextGenerateV2",
        )
        scalar_rule = parent.replacements[0]
        copied_inputs = tuple(
            {
                name: mapping
                for case in scalar_rule.cases
                for name, mapping in case.inputs
                if name not in media
            }.items()
        )
        return replace(
            declared,
            replacements=(
                *(
                    replace(
                        rule,
                        cases=tuple(replace(case, inputs=copied_inputs) for case in rule.cases),
                    )
                    for rule in declared.replacements
                ),
                *(
                    ReplacementRule(
                        from_type=source,
                        source_body=parent.body,
                        cases=tuple(
                            replace(
                                case,
                                to=declared.node_type,
                                inputs=copied_inputs,
                                input_families=tuple(
                                    (
                                        family,
                                        InputFamilyMapping.from_members(
                                            InputFamilyMember.build(
                                                f"{name}1",
                                                inputs={name: MappingSource.copy(name)},
                                            )
                                        ),
                                    )
                                    for name, (family, _) in media.items()
                                ),
                            )
                            for case in scalar_rule.cases
                        ),
                    )
                    for source in ("TextGenerate", parent.node_type)
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        prompt: str,
        max_length: int,
        sampling_mode: Record,
        images: Members[Item] = Members[Item](),
        videos: Members[Item] = Members[Item](),
        audios: Members[Item] = Members[Item](),
        thinking: bool = False,
        use_default_template: bool = True,
        mtp: str = "auto",
        system_prompt: str = "",
        model_state: Any = None,
        image: object = None,
        video: object = None,
        audio: object = None,
    ) -> Mapping[str, object]:
        text, reasoning, state = generate_prompt(
            clip=clip,
            prompt=prompt,
            max_length=max_length,
            sampling_mode=sampling_mode,
            images=images,
            videos=videos,
            audios=audios,
            thinking=thinking,
            use_default_template=use_default_template,
            mtp=mtp,
            system_prompt=system_prompt,
            model_state=model_state,
            image=image,
            video=video,
            audio=audio,
        )
        return cls.outputs(generated_text=text, thinking=reasoning, model_state=state)
