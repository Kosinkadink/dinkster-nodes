"""Compare original samples without matching, rendering or normalizing the inputs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import closing
from typing import Any, cast

import numpy as np
from dinkster_api.v1 import (
    ABSENT,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    array_metrics,
    effective_audio_facts,
    effective_video_facts,
    iter_video_pixels,
    materialize_audio,
    materialize_image,
    materialize_latent,
)
from dinkster_pack_helpers.declaration_types import (
    AUDIO,
    BOOLEAN,
    FLOAT,
    IMAGE,
    LATENT,
    MASK,
    STRING,
    VIDEO,
)


def _pair(kind: TypeExpr) -> tuple[Input, Input]:
    return Input("a", kind), Input("b", kind)


def _array(value: Any) -> np.ndarray[Any, Any]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().double().numpy()
    return np.asarray(value, dtype=np.float64)


def _delta(a: Any, b: Any) -> np.ndarray[Any, Any]:
    left, right = _array(a), _array(b)
    if left.shape != right.shape or not left.size:
        raise ValueError(f"Expected matching nonempty shapes, got {left.shape} and {right.shape}.")
    result = left - right
    if not np.isfinite(result).all():
        raise ValueError("Samples must be finite.")
    return result


class Difference(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.difference",
            display_name="Difference",
            category="compare",
            description="Absolute channel differences, including alpha. No gain or clipping.",
            body=(*_pair(IMAGE), Output("difference", IMAGE)),
        )

    @classmethod
    def execute(cls, *, a: object, b: object) -> Mapping[str, object]:
        delta = _delta(materialize_image(a), materialize_image(b))
        return cls.outputs(difference=np.abs(delta).astype(np.float32))


class MeasureImages(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.measure_images",
            display_name="Measure Images",
            category="compare",
            description="Unit peak, including alpha. SSIM weights non-overlapping 8x8 tiles and "
            "smaller edge tiles equally. Infinite PSNR for identical images leaves dB absent.",
            body=(
                *_pair(IMAGE),
                Output("mean_error", FLOAT),
                Output("max_error", FLOAT),
                Output("psnr_db", FLOAT, optional=True),
                Output("identical", BOOLEAN),
                Output("ssim", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, a: object, b: object) -> Mapping[str, object]:
        metrics = array_metrics(
            _array(materialize_image(a)), _array(materialize_image(b)), image=True
        )
        mse = cast(float, metrics["mean_squared_error"])
        return cls.outputs(
            mean_error=metrics["mean_absolute_error"],
            max_error=metrics["max_absolute_error"],
            psnr_db=-10 * math.log10(mse) if mse else ABSENT,
            identical=mse == 0,
            ssim=metrics["ssim_8x8_data_range_1"],
        )


class MeasureMasks(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.measure_masks",
            display_name="Measure Masks",
            category="compare",
            description="Absolute soft difference. Selects pixels at or above threshold. "
            "Two empty masks score 1; one empty mask scores 0.",
            body=(
                *_pair(MASK),
                Input(
                    "threshold", FLOAT, default=0.5, widget=NumberWidget(min=0, max=1, step=0.01)
                ),
                Output("difference", MASK),
                Output("iou", FLOAT),
                Output("dice", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, a: object, b: object, threshold: float = 0.5) -> Mapping[str, object]:
        left, right = _array(materialize_image(a)), _array(materialize_image(b))
        delta = _delta(left, right)
        x, y = left >= threshold, right >= threshold
        common = np.count_nonzero(x & y)
        union = np.count_nonzero(x | y)
        return cls.outputs(
            difference=np.abs(delta).astype(np.float32),
            iou=common / union if union else 1.0,
            dice=2 * common / (union + common) if union else 1.0,
        )


def _match(left: Mapping[str, object], right: Mapping[str, object], *fields: str) -> None:
    for field in fields:
        if left.get(field) != right.get(field):
            raise ValueError(f"Different {field}: {left.get(field)} and {right.get(field)}.")


def _match_offsets(a: Mapping[str, Any], b: Mapping[str, Any], *, video: bool) -> None:
    _match(a, b, "offset", "start_time", "offset_samples")
    if a.get("timeline") != b.get("timeline"):
        raise ValueError("Cannot verify source offsets across different timeline documents.")

    # A decoder rebases each clip, so validate every boundary before reading samples.
    def windows(value: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        return [
            edit
            for edit in value.get("edits", ())
            if {"trim", "frames", "select_range", "concat"}.intersection(edit)
        ]

    left, right = windows(a), windows(b)
    if len(left) != len(right):
        raise ValueError("Different source offsets or clip boundaries.")
    for x, y in zip(left, right, strict=True):
        if "concat" not in x or "concat" not in y:
            if x != y:
                raise ValueError("Different source offsets or clip windows.")
            continue
        if len(x["concat"]) != len(y["concat"]):
            raise ValueError("Different concatenated clip counts.")
        for first, second in zip(x["concat"], y["concat"], strict=True):
            if video:
                _match(
                    effective_video_facts(first),
                    effective_video_facts(second),
                    "duration",
                    "frame_count",
                    "fps",
                )
            else:
                _match(
                    effective_audio_facts(first),
                    effective_audio_facts(second),
                    "frames",
                    "sample_rate",
                )
            _match_offsets(first, second, video=video)


class MeasureVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.measure_video",
            display_name="Measure Video",
            category="compare",
            description="Mean absolute error per frame. First worst timestamp in seconds.",
            body=(
                *_pair(VIDEO),
                Output("frame_errors", TypeExpr.list_of(FLOAT)),
                Output("mean_error", FLOAT),
                Output("worst_error", FLOAT),
                Output("worst_seconds", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, a: Mapping[str, object], b: Mapping[str, object]) -> Mapping[str, object]:
        _match(
            effective_video_facts(a),
            effective_video_facts(b),
            "fps",
            "width",
            "height",
            "duration",
            "frame_count",
        )
        _match_offsets(a, b, video=True)
        errors: list[float] = []
        worst, when = -1.0, 0.0
        with closing(iter_video_pixels(a)) as left, closing(iter_video_pixels(b)) as right:
            for (t, x), (u, y) in zip(left, right, strict=True):
                if t != u:
                    raise ValueError(f"Different frame timestamps: {t} and {u}.")
                error = float(np.abs(_delta(x, y)).mean())
                errors.append(error)
                if error > worst:
                    worst, when = error, float(t)
        if not errors:
            raise ValueError("Videos must contain frames.")
        return cls.outputs(
            frame_errors=errors,
            mean_error=math.fsum(errors) / len(errors),
            worst_error=worst,
            worst_seconds=when,
        )


class MeasureAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.measure_audio",
            display_name="Measure Audio",
            category="compare",
            description="Signed A minus B without clipping or loudness adjustment.",
            body=(
                *_pair(AUDIO),
                Output("residual", AUDIO),
                Output("peak", FLOAT),
                Output("rms", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, a: Mapping[str, object], b: Mapping[str, object]) -> Mapping[str, object]:
        facts = effective_audio_facts(a)
        _match(
            facts, effective_audio_facts(b), "sample_rate", "channels", "layout", "frames", "batch"
        )
        _match_offsets(a, b, video=False)
        delta = _delta(materialize_audio(a)["waveform"], materialize_audio(b)["waveform"])
        return cls.outputs(
            residual={
                "waveform": delta.astype(np.float32),
                "sample_rate": facts["sample_rate"],
                "layout": facts["layout"],
            },
            peak=float(np.abs(delta).max()),
            rms=math.sqrt(float(np.mean(delta**2))),
        )


def _measure_schema(name: str, label: str, kind: TypeExpr) -> NodeSchema:
    return NodeSchema(
        node_type=f"dinkster.image.{name}",
        display_name=label,
        category="compare",
        description="Passes when no stream exceeds the absolute tolerance.",
        body=(
            *_pair(kind),
            Input("tolerance", FLOAT, default=0.0, widget=NumberWidget(min=0, step=0.000001)),
            Output("streams", TypeExpr.list_of(STRING)),
            Output("mean_errors", TypeExpr.list_of(FLOAT)),
            Output("max_errors", TypeExpr.list_of(FLOAT)),
            Output("cosines", TypeExpr.list_of(FLOAT)),
            Output("max_error", FLOAT),
            Output("worst_stream", STRING),
            Output("passed", BOOLEAN),
        ),
    )


def _measure(cls: type[Node], a: Any, b: Any, tolerance: float) -> Mapping[str, object]:
    if isinstance(a, MultiStreamLatent) or isinstance(b, MultiStreamLatent):
        if not isinstance(a, MultiStreamLatent) or not isinstance(b, MultiStreamLatent):
            raise ValueError("Latent stream roles must match.")
        left, right = cast(MultiStreamLatent[Any], a), cast(MultiStreamLatent[Any], b)
        if not left.same_topology(right):
            raise ValueError("Latent stream roles must match.")
        pairs = [(s.role, s.payload, right.by_role(s.role)) for s in left.streams]
    else:
        pairs = [("samples", a, b)]
    scores = [array_metrics(_array(x), _array(y), image=False) for _, x, y in pairs]
    maxima = [cast(float, s["max_absolute_error"]) for s in scores]
    peak = max(maxima)
    return cls.outputs(
        streams=[role for role, _, _ in pairs],
        mean_errors=[s["mean_absolute_error"] for s in scores],
        max_errors=maxima,
        cosines=[s["cosine_similarity"] for s in scores],
        max_error=peak,
        worst_stream=pairs[maxima.index(peak)][0],
        passed=peak <= tolerance,
    )


class MeasureLatents(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _measure_schema("measure_latents", "Measure Latents", LATENT)

    @classmethod
    def execute(cls, *, a: object, b: object, tolerance: float = 0.0) -> Mapping[str, object]:
        return _measure(
            cls, materialize_latent(a)["samples"], materialize_latent(b)["samples"], tolerance
        )


class MeasureNumbers(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _measure_schema("measure_numbers", "Measure Numbers", TypeExpr.list_of(FLOAT))

    @classmethod
    def execute(
        cls, *, a: list[float], b: list[float], tolerance: float = 0.0
    ) -> Mapping[str, object]:
        return _measure(cls, a, b, tolerance)


NODES = (
    Difference,
    MeasureImages,
    MeasureMasks,
    MeasureVideo,
    MeasureAudio,
    MeasureLatents,
    MeasureNumbers,
)
