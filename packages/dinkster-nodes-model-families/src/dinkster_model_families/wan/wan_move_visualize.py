from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_FLOAT,
    CORE_INT,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    coerce_points,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import POINTS as _POINTS

from .wan_move_tracks import points_tensors


def _draw(
    video: Any,
    tracks: Any,
    visibility: Any,
    line_resolution: int,
    circle_size: int,
    opacity: float,
    line_width: int,
) -> Any:
    numpy = importlib.import_module("numpy")
    image = importlib.import_module("PIL.Image")
    drawing = importlib.import_module("PIL.ImageDraw")
    colors = ((102, 153, 255), (0, 255, 255), (255, 255, 0), (255, 102, 204), (0, 255, 0))
    frames, paths = video.byte().cpu().numpy(), tracks.long().detach().cpu().numpy()
    visible = visibility.detach().cpu().numpy()
    result: list[Any] = []
    for time, frame in enumerate(frames):
        overlay = image.new("RGBA", (frame.shape[1], frame.shape[0]), (0, 0, 0, 0))
        draw = drawing.Draw(overlay)
        polylines: list[Any] = []
        for track in range(paths.shape[1]):
            if not visible[time, track]:
                continue
            x, y = paths[time, track]
            color = colors[track % len(colors)] + (int(255 * opacity),)
            draw.ellipse(
                (x - circle_size, y - circle_size, x + circle_size, y + circle_size), fill=color
            )
            start = max(time - line_resolution, 0)
            hidden = numpy.flatnonzero(~visible[start : time + 1, track])
            if hidden.size:
                start += int(hidden[-1]) + 1
            points = paths[start : time + 1, track][::-1]
            if len(points) > 1:
                polylines.append((points, color[:3]))
        layer = numpy.array(overlay)
        alpha = layer[:, :, 3:4] / 255.0
        frame_rgb = layer[:, :, :3] * alpha + frame.astype(numpy.float32) * (1 - alpha)
        if polylines:
            trail_overlay = image.new("RGBA", (frame.shape[1], frame.shape[0]), (0, 0, 0, 0))
            trail_draw = drawing.Draw(trail_overlay, "RGBA")
            for points, color in polylines:
                lengths = [
                    ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                    for a, b in zip(points[:-1], points[1:], strict=False)
                ]
                length = sum(lengths)
                if not length:
                    continue
                walked = 0.0
                for (start, end), segment in zip(
                    zip(points[:-1], points[1:], strict=False), lengths, strict=True
                ):
                    steps = max(int(segment), 1)
                    for step in range(steps):
                        ratio = (walked + step / steps * segment) / length
                        x = int(start[0] + (end[0] - start[0]) * step / steps)
                        y = int(start[1] + (end[1] - start[1]) * step / steps)
                        trail_draw.line(
                            [(x, y), (x + 1, y)],
                            fill=color + (int(255 * (1 - ratio) * opacity),),
                            width=max(int(line_width * (1 - ratio)), 1),
                        )
                    walked += segment
            trail_layer = numpy.array(trail_overlay)
            alpha = trail_layer[:, :, 3:4] / 255.0
            frame_rgb = trail_layer[:, :, :3] * alpha + frame_rgb * (1 - alpha)
        result.append(image.fromarray(frame_rgb.astype(numpy.uint8)))
    return result


class WanMoveVisualizeTracks(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan_move_visualize_tracks",
            category="model/conditioning/wan/move",
            body=(
                Input("images", _IMAGE),
                Input("tracks", _POINTS, required=False, label="points"),
                Input(
                    "line_resolution",
                    TypeExpr.concrete(CORE_INT),
                    default=24,
                    widget=NumberWidget(min=1, max=1024),
                ),
                Input(
                    "opacity",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=0.75,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                ),
                Section(
                    "advanced",
                    label="Track Style",
                    collapsed=True,
                    rows=(
                        Input(
                            "circle_size",
                            TypeExpr.concrete(CORE_INT),
                            default=12,
                            widget=NumberWidget(min=1, max=128),
                        ),
                        Input(
                            "line_width",
                            TypeExpr.concrete(CORE_INT),
                            default=16,
                            widget=NumberWidget(min=1, max=128),
                        ),
                    ),
                ),
                Output("IMAGE", _IMAGE),
            ),
            display_name="WanMove Visualize Tracks",
        )
        return with_identity_replacement(schema, "WanMoveVisualizeTracks")

    @classmethod
    def execute(
        cls,
        *,
        images: object,
        line_resolution: int,
        circle_size: int,
        opacity: float,
        line_width: int,
        tracks: object | None = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        image = materialize_image(images)
        if tracks is None:
            return cls.outputs(IMAGE=image)
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        value = coerce_points(tracks)
        length = max(image.shape[0], len(value.frames))
        if image.shape[0] == 1:
            image = image.repeat(length, 1, 1, 1)
        elif image.shape[0] != length:
            raise ValueError("images must have one frame or match the points frame count")
        path, visibility = points_tensors(
            value, width=image.shape[2], height=image.shape[1], length=length, torch=torch
        )
        frames = _draw(
            image * 255.0,
            path,
            visibility,
            line_resolution,
            circle_size,
            opacity,
            line_width,
        )
        numpy = importlib.import_module("numpy")
        return cls.outputs(
            IMAGE=torch.from_numpy(
                numpy.stack([frame_array for frame_array in map(numpy.array, frames)])
            )
            .movedim(-1, 1)
            .float()
            .movedim(1, -1)
            .to(management.intermediate_device())
            / 255.0
        )
