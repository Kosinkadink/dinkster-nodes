"""Text generation through the loaded text encoder's native generation API."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from time import monotonic
from typing import Any, cast

from dinkster_api.v1 import (
    AUDIO_TYPE,
    CLIP_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    BooleanWidget,
    Choice,
    ComboWidget,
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
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementRule,
    Section,
    StringWidget,
    TypeExpr,
    initialize_inference_process,
    materialize_audio,
    materialize_image,
    report_progress,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import STRING as _STRING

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
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input(
                    "prompt",
                    _STRING,
                    default="",
                    widget=StringWidget(multiline=True, dynamic_prompts=True),
                ),
                Input("image", TypeExpr.concrete(IMAGE_TYPE), required=False),
                Input(
                    "video",
                    TypeExpr.concrete(IMAGE_TYPE),
                    required=False,
                    tooltip=(
                        "Video frames as image batch. Assumed to be 24 FPS; "
                        "subsampled to 1 FPS internally."
                    ),
                ),
                Input("audio", TypeExpr.concrete(AUDIO_TYPE), required=False),
                Input(
                    "max_length",
                    TypeExpr.concrete(CORE_INT),
                    default=512,
                    widget=NumberWidget(min=1, max=32768),
                ),
                Choice(
                    "sampling_mode",
                    options=(
                        Option(
                            "on",
                            rows=(
                                Input(
                                    "temperature",
                                    TypeExpr.concrete(CORE_FLOAT),
                                    default=0.7,
                                    widget=NumberWidget(min=0.01, max=2.0, step=0.05),
                                ),
                                Input(
                                    "top_k",
                                    TypeExpr.concrete(CORE_INT),
                                    default=64,
                                    widget=NumberWidget(min=0, max=1000),
                                ),
                                Input(
                                    "top_p",
                                    TypeExpr.concrete(CORE_FLOAT),
                                    default=0.95,
                                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                                ),
                                Input(
                                    "min_p",
                                    TypeExpr.concrete(CORE_FLOAT),
                                    default=0.05,
                                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                                ),
                                Input(
                                    "repetition_penalty",
                                    TypeExpr.concrete(CORE_FLOAT),
                                    default=1.05,
                                    widget=NumberWidget(min=0.0, max=5.0, step=0.01),
                                ),
                                Input(
                                    "seed",
                                    TypeExpr.concrete(CORE_INT),
                                    default=0,
                                    widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                                    after_run="fixed",
                                    seed=cls is TextGenerate,
                                ),
                                Input(
                                    "presence_penalty",
                                    TypeExpr.concrete(CORE_FLOAT),
                                    required=False,
                                    default=0.0,
                                    widget=NumberWidget(min=0.0, max=5.0, step=0.01),
                                ),
                            ),
                        ),
                        Option("off"),
                    ),
                    label="sampling mode",
                ),
                Input(
                    "thinking",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    required=False,
                    default=False,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                    tooltip="Operate in thinking mode if the model supports it.",
                ),
                Input(
                    "mtp",
                    TypeExpr.concrete(CORE_COMBO),
                    label="predict multiple tokens",
                    required=False,
                    default="auto",
                    widget=ComboWidget(
                        (
                            "auto",
                            "off",
                            "2",
                            "3",
                            "4",
                            "5",
                            "tree2s1",
                            "tree2s2",
                            "tree3s1",
                            "tree4s1m8",
                        )
                    ),
                    tooltip=(
                        "Drafts and checks several tokens at once; auto adjusts how many, "
                        "while numbered and tree modes fix the draft size. "
                        "Has no effect without multi-token-prediction weights, and may change "
                        "the text produced with the same seed."
                    ),
                ),
                Input(
                    "system_prompt",
                    _STRING,
                    required=False,
                    pin_first=True,
                    widget=StringWidget(multiline=False),
                    tooltip=(
                        "Replaces the system prompt in the model's chat template. "
                        "Ignored when the default template is not used."
                    ),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "use_default_template",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            required=False,
                            default=True,
                            tooltip="Use the built in system prompt/template if the model has one.",
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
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


def _generate_with_progress(clip: Any, tokens: Any, max_length: int, **sampling: Any) -> str:
    stream_generated_tokens = importlib.import_module(
        "dinkster_inference.text_encoders.token_stream"
    ).stream_generated_tokens
    reporting_context = copy_context()

    def decode_and_report(ids: list[int], final: bool = False) -> str:
        text: str = clip.decode(ids)
        report_progress(len(ids), max_length, text=text if final else text.rstrip("\ufffd"))
        return text

    with ThreadPoolExecutor(max_workers=1) as decoder:
        pending: Future[str] | None = None
        next_preview = 0.0

        def preview_tokens(ids: list[int]) -> None:
            nonlocal pending, next_preview
            now = monotonic()
            if now < next_preview:
                return
            next_preview = now + 0.1
            if pending is not None:
                if not pending.done():
                    return
                pending.result()
            # Generation appends to ids while decoding runs in its own context.
            pending = decoder.submit(reporting_context.run, decode_and_report, ids[:])

        with stream_generated_tokens(preview_tokens):
            generated_ids = clip.generate(tokens, max_length=max_length, **sampling)
        if pending is not None:
            pending.result()
        return decoder.submit(
            reporting_context.run, decode_and_report, generated_ids, True
        ).result()


def generate_text(
    clip: Any,
    tokens: Any,
    prompt: str,
    max_length: int,
    sampling: Record,
    mtp: str,
    state: Any = None,
) -> tuple[str, str]:
    generated_text = _generate_with_progress(
        clip,
        tokens,
        max_length,
        do_sample=sampling.key == "on",
        temperature=sampling.get("temperature", 1.0),
        top_k=sampling.get("top_k", 50),
        top_p=sampling.get("top_p", 1.0),
        min_p=sampling.get("min_p", 0.0),
        repetition_penalty=sampling.get("repetition_penalty", 1.0),
        presence_penalty=sampling.get("presence_penalty", 0.0),
        seed=sampling.get("seed"),
        mtp={"off": False, "auto": True}.get(mtp, mtp),
        **({"state": state} if state is not None else {}),
    )
    reasoning, separator, text = generated_text.partition("</think>")
    if not separator and not reasoning.lstrip().startswith("<think>"):
        if isinstance(tokens, dict):
            tokens = next(iter(cast("dict[str, Any]", tokens).values()))
        prompt_ids = (
            tokens
            if isinstance(tokens[-1], int)
            else [
                token[0]
                for token in cast("list[Any]", tokens[-1])
                if isinstance(token, tuple) and isinstance(token[0], int)
            ]
        )
        if not prompt.rstrip().endswith("<think>") and not clip.decode(
            prompt_ids[-4:]
        ).rstrip().endswith("<think>"):
            reasoning, text = "", generated_text
    return text.strip(), reasoning.replace("<think>", "", 1).strip()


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
        initialize_inference_process()
        state = (
            importlib.import_module("dinkster_inference.model_state").ModelState()
            if model_state is None
            else model_state.copy()
        )
        if not use_default_template or state.metadata:
            system_prompt = ""
        image_batches = [materialize_image(item.value) for item in images if item.value is not None]
        video_batches = [materialize_image(item.value) for item in videos if item.value is not None]
        audio_inputs = [materialize_audio(item.value) for item in audios if item.value is not None]
        # A lone member retains the scalar batch's custom-template binding.
        if len(image_batches) == 1:
            image, image_batches = image_batches[0], []
        if len(video_batches) == 1:
            video, video_batches = video_batches[0], []
        if len(audio_inputs) == 1:
            audio, audio_inputs = audio_inputs[0], []
        tokens = clip.tokenize(
            prompt,
            image=materialize_image(image) if image is not None else None,
            images=[
                batch[index : index + 1]
                for batch in image_batches
                for index in range(batch.shape[0])
            ],
            video=materialize_image(video) if video is not None else None,
            videos=video_batches,
            audio=materialize_audio(audio) if audio is not None else None,
            audios=audio_inputs,
            skip_template=not use_default_template,
            min_length=1,
            thinking=thinking,
            system_prompt=system_prompt,
        )
        text, reasoning = generate_text(clip, tokens, prompt, max_length, sampling_mode, mtp, state)
        return cls.outputs(generated_text=text, thinking=reasoning, model_state=state)
