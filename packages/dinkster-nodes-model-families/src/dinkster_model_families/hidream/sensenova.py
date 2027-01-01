"""SenseNova image thinking and interleaved text/image conversation state."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    BLOCKED,
    CLIP_TYPE,
    CORE_BOOLEAN,
    CORE_INT,
    IMAGE_TYPE,
    Choice,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    TypeExpr,
    Use,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CONDITIONING as CONDITIONING
from dinkster_pack_helpers.declaration_types import LATENT as LATENT
from dinkster_pack_helpers.declaration_types import STRING as STRING


def _protocol() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.ldm.sensenova.conditioning")


def _conditioning_tokens(metadata: Any) -> dict[str, Any]:
    return {
        key: metadata[key]
        for key in (
            "text_input_ids",
            "reference_latents",
            "sensenova_prompt",
            "sensenova_thinking_start",
            "sensenova_interleave_expanded",
            "sensenova_interleave_start",
        )
        if key in metadata
    }


def _encode(clip: Any, conditioning: Any, image_only: bool = False) -> list[Any]:
    output: list[Any] = []
    for _, metadata in conditioning:
        tokens = _conditioning_tokens(metadata)
        tokens["image_only"] = image_only
        for tensor, encoded in clip.encode_from_tokens_scheduled(tokens):
            output.append([tensor, {**metadata, **encoded}])
    return output


def _prepare(clip: Any, conditioning: Any, mode: str, thinking: bool) -> list[Any]:
    torch = importlib.import_module("torch")
    prepared: list[Any] = []
    for tensor, metadata in conditioning:
        if metadata.get("sensenova_interleave_expanded"):
            prepared.append([tensor, metadata])
            continue
        if "sensenova_prompt" not in metadata:
            raise ValueError(
                "Use CLIP Text Encode with SenseNova CLIP before SenseNova conditioning."
            )
        tokens = clip.tokenize(metadata["sensenova_prompt"], mode=mode, thinking=thinking)
        input_ids = torch.tensor(
            [[int(value[0]) for value in batch] for batch in tokens["sensenova_u15"]],
            dtype=torch.long,
        )
        updated = {**metadata, "text_input_ids": input_ids}
        updated.pop("sensenova_thinking_start", None)
        prepared.append([tensor, updated])
    return prepared


def _expand(metadata: Any, image_only: bool) -> dict[str, Any]:
    expanded = dict(metadata)
    if expanded.get("sensenova_interleave_expanded"):
        return expanded
    protocol = _protocol()
    input_ids = expanded["text_input_ids"]
    # Strip only the template's request, never a request in a resumed history.
    if input_ids.shape[1] and input_ids[0, -1] == protocol.IMAGE_START_ID:
        input_ids = input_ids[:, :-1]
    input_ids, references = protocol.expand_interleave_inputs(
        input_ids, expanded.get("reference_latents"), image_only
    )
    expanded.update(
        text_input_ids=input_ids,
        reference_latents=references,
        sensenova_interleave_expanded=True,
        sensenova_interleave_pending_image=False,
        sensenova_interleave_start=input_ids.shape[1],
        sensenova_interleave_input_images=len(references),
    )
    return expanded


def _append_tokens(metadata: Any, token_ids: Any, image_requested: bool) -> dict[str, Any]:
    updated = dict(metadata)
    if token_ids:
        torch = importlib.import_module("torch")
        suffix = updated["text_input_ids"].new_tensor(token_ids).unsqueeze(0)
        updated["text_input_ids"] = torch.cat((updated["text_input_ids"], suffix), dim=1)
    updated["sensenova_interleave_pending_image"] = image_requested
    return updated


def _append_image(metadata: Any, samples: Any) -> dict[str, Any]:
    if not metadata.get("sensenova_interleave_pending_image"):
        raise ValueError("SenseNova interleave received an image without an image request.")
    image_tokens, image = _protocol().prepare_interleave_image(samples)
    updated = _append_tokens(metadata, image_tokens, False)
    updated["reference_latents"] = [*(metadata.get("reference_latents") or []), image]
    return updated


def _generate(clip: Any, metadata: Any, max_tokens: int, stop_token: int) -> tuple[Any, Any]:
    tokens = _conditioning_tokens(metadata)
    tokens["stop_token_ids"] = (stop_token,)
    token_ids = clip.generate(tokens, do_sample=False, max_length=max_tokens)
    end = _protocol().IM_END_ID
    stop = token_ids[-1] if token_ids and token_ids[-1] in (stop_token, end) else None
    if stop == end:
        token_ids.pop()
    return token_ids, stop


def _decode(clip: Any, token_ids: Any) -> str:
    image_start = _protocol().IMAGE_START_ID
    text_tokens = [token for token in token_ids if token != image_start]
    return clip.decode(text_tokens, skip_special_tokens=True) if text_tokens else ""


def _thinking_span(clip: Any, token_ids: Any) -> tuple[int, int]:
    protocol = _protocol()
    start = next(
        (index for index, token in enumerate(token_ids) if token == protocol.THINK_START_ID),
        len(token_ids),
    )
    if start == len(token_ids) or clip.decode(token_ids[:start], skip_special_tokens=False).strip():
        return len(token_ids), len(token_ids)
    end = next(
        (
            index
            for index in range(start + 1, len(token_ids))
            if token_ids[index] == protocol.THINK_END_ID
        ),
        len(token_ids),
    )
    return start, end


class SenseNovaConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.hidream.sense_nova_conditioning",
                display_name="SenseNova Conditioning",
                category="model/sampling/sensenova",
                description=(
                    "Encode reference images, image thinking, interleaved text or self-correction. "
                    "Connect HiDream-O1 reference images before this node "
                    "and sample images normally."
                ),
                body=(
                    Input("clip", TypeExpr.concrete(CLIP_TYPE), required=False),
                    Input("conditioning", CONDITIONING),
                    Input("negative", CONDITIONING, required=False),
                    Choice(
                        "task",
                        options=(
                            Option("image"),
                            Option("image thinking"),
                            Option(
                                "interleave",
                                rows=(
                                    Input(
                                        "thinking",
                                        TypeExpr.concrete(CORE_BOOLEAN),
                                        default=True,
                                    ),
                                    Use("samples"),
                                ),
                            ),
                            Option("self-correction", rows=(Use("samples"),)),
                        ),
                        shared=(Input("samples", LATENT, required=False),),
                        tooltip="The task sets the prompt template and stopping behavior.",
                    ),
                    Input(
                        "max_tokens",
                        TypeExpr.concrete(CORE_INT),
                        default=1024,
                        widget=NumberWidget(min=1, max=8192),
                    ),
                    Output("conditioning", CONDITIONING),
                    Output("generated_text", STRING, preview=True),
                    Output("negative", CONDITIONING),
                    Output("image_requested", TypeExpr.concrete(CORE_BOOLEAN)),
                ),
            ),
            "SenseNovaConditioning",
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning: Any,
        task: Record,
        max_tokens: int,
        clip: Any = None,
        negative: Any = None,
    ) -> Mapping[str, object]:
        name = task.key
        if name not in ("image", "image thinking", "interleave", "self-correction"):
            raise ValueError(f"Unknown SenseNova task: {name}")
        if not conditioning or conditioning[0][1].get("sensenova_interleave_finished"):
            return cls.outputs(
                conditioning=conditioning,
                generated_text="",
                negative=negative or [],
                image_requested=False,
            )
        if clip is None:
            raise ValueError("Connect CLIP to SenseNova conditioning.")
        protocol = _protocol()
        if name == "image":
            return cls.outputs(
                conditioning=_encode(clip, conditioning),
                generated_text="",
                negative=_encode(clip, negative or [], image_only=True),
                image_requested=True,
            )
        mode = "interleave" if name == "interleave" else "image"
        thinking = name == "image thinking" or (name == "interleave" and task["thinking"])
        positive = _prepare(clip, conditioning, mode, bool(thinking))
        if name == "image thinking":
            if len(positive) != 1:
                raise ValueError("SenseNova conditioning requires one positive conditioning entry.")
            metadata = positive[0][1]
            if metadata.get("text_input_ids") is None:
                raise ValueError("SenseNova conditioning requires SenseNova text conditioning.")
            ids, stop = _generate(clip, metadata, max_tokens, protocol.THINK_END_ID)
            text = _decode(clip, ids[:-1] if stop == protocol.THINK_END_ID else ids)
            input_ids = metadata["text_input_ids"]
            suffix = input_ids.new_tensor([*ids, *protocol.THINK_SUFFIX_IDS]).unsqueeze(0)
            torch = importlib.import_module("torch")
            updated = {
                **metadata,
                "text_input_ids": torch.cat((input_ids, suffix), dim=1),
                "sensenova_thinking_start": input_ids.shape[1],
            }
            return cls.outputs(
                conditioning=_encode(clip, [[positive[0][0], updated]]),
                generated_text=text,
                negative=_encode(clip, negative or [], image_only=True),
                image_requested=True,
            )
        negative = _prepare(clip, negative or [], mode, False)
        if len(positive) != 1 or len(negative) != 1:
            raise ValueError("SenseNova interleave requires one positive and one negative entry.")
        positive_metadata = _expand(positive[0][1], image_only=False)
        negative_metadata = _expand(negative[0][1], image_only=True)
        pending = bool(positive_metadata.get("sensenova_interleave_pending_image"))
        if pending != bool(negative_metadata.get("sensenova_interleave_pending_image")):
            raise ValueError("SenseNova interleave conditioning histories are out of sync.")
        samples = task.get("samples")
        latent = materialize_latent(samples).get("samples") if samples is not None else None
        if pending:
            if latent is None:
                raise ValueError("SenseNova interleave is waiting for samples from the sampler.")
            positive_metadata = _append_image(positive_metadata, latent)
            negative_metadata = _append_image(negative_metadata, latent)
        elif latent is not None:
            raise ValueError("SenseNova interleave received samples before requesting an image.")
        ids, stop = _generate(clip, positive_metadata, max_tokens, protocol.IMAGE_START_ID)
        image_requested = stop == protocol.IMAGE_START_ID
        positive_metadata = _append_tokens(positive_metadata, ids, image_requested)
        positive_metadata["sensenova_interleave_finished"] = stop == protocol.IM_END_ID
        if image_requested:
            negative_ids = negative_metadata["text_input_ids"]
            image_start = (
                []
                if negative_ids.shape[1] and negative_ids[0, -1] == protocol.IMAGE_START_ID
                else [protocol.IMAGE_START_ID]
            )
            negative_metadata = _append_tokens(negative_metadata, image_start, True)
        history = positive_metadata["text_input_ids"][
            0, positive_metadata["sensenova_interleave_start"] :
        ].tolist()
        think_start, think_end = _thinking_span(clip, history)
        stage_start = len(history) - len(ids)
        text = _decode(
            clip,
            [
                token
                for index, token in enumerate(ids, start=stage_start)
                if index not in (think_start, think_end)
            ],
        )
        return cls.outputs(
            conditioning=_encode(clip, [[positive[0][0], positive_metadata]]),
            generated_text=text,
            negative=_encode(clip, [[negative[0][0], negative_metadata]]),
            image_requested=image_requested,
        )


class SenseNovaInterleaveDecode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.hidream.sense_nova_interleave_decode",
                display_name="SenseNova Interleave Decode",
                category="model/sampling/sensenova",
                description=(
                    "Extract text, images and thinking from SenseNova interleave history. "
                    "Input references are excluded; image consumers skip when none were generated."
                ),
                body=(
                    Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                    Input("conditioning", CONDITIONING),
                    Input("samples", LATENT, required=False),
                    Output("text", STRING),
                    Output("images", TypeExpr.list_of(TypeExpr.concrete(IMAGE_TYPE))),
                    Output("thinking", STRING),
                ),
            ),
            "SenseNovaInterleaveDecode",
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        conditioning: Any,
        samples: Any = None,
    ) -> Mapping[str, object]:
        if len(conditioning) != 1 or "sensenova_interleave_start" not in conditioning[0][1]:
            raise ValueError("SenseNova interleave decode requires interleave conditioning.")
        metadata = conditioning[0][1]
        if metadata["sensenova_interleave_pending_image"]:
            if samples is None:
                raise ValueError(
                    "SenseNova interleave decode is waiting for the last sampler output."
                )
            metadata = _append_image(metadata, materialize_latent(samples)["samples"])
        ids: list[int] = metadata["text_input_ids"][
            0, metadata["sensenova_interleave_start"] :
        ].tolist()
        start, end = _thinking_span(clip, ids)
        thinking_ids = ids[start + 1 : end] if start < len(ids) else []
        if start < len(ids):
            ids = ids[end + 1 :]
        protocol = _protocol()
        outputs: list[str] = []
        for tokens, is_thinking in ((ids, False), (thinking_ids, True)):
            parts: list[str] = []
            text_tokens: list[int] = []
            for token in tokens:
                if token == protocol.IMAGE_START_ID:
                    parts.append(clip.decode(text_tokens, skip_special_tokens=True))
                    text_tokens = []
                    if not is_thinking:
                        parts.append("<image>")
                elif token not in (protocol.IMAGE_CONTEXT_ID, protocol.IMAGE_END_ID):
                    text_tokens.append(token)
            parts.append(clip.decode(text_tokens, skip_special_tokens=True))
            outputs.append(
                "\n\n".join(part.strip() for part in parts if part.strip())
                if is_thinking
                else "".join(parts)
            )
        images = [
            reference.clamp(0.0, 1.0)
            for reference in metadata["reference_latents"][
                metadata["sensenova_interleave_input_images"] :
            ]
        ]
        return cls.outputs(
            text=outputs[0],
            images=images or BLOCKED("No images were generated"),
            thinking=outputs[1],
        )
