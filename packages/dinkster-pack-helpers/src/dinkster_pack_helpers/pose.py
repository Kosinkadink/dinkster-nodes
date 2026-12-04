"""Shared pose frames and their portable value codec."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from dinkster_api.v1 import POSE_TYPE, TypeRegistry

MAX_POSE_DIMENSION = 16_384
MAX_POSE_SKELETONS = 1_024
MAX_SKELETON_KEYPOINTS = 4_096
MAX_SKELETON_EDGES = 8_192
MAX_KEYPOINT_COORDINATE = 32_767.0
MAX_POSE_JSON_DEPTH = 1_000
POSE_KINDS = frozenset(("person", "face", "left_hand", "right_hand", "animal"))

BODY_EDGES = (
    (1, 2),
    (1, 5),
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (1, 11),
    (11, 12),
    (12, 13),
    (1, 0),
    (0, 14),
    (14, 16),
    (0, 15),
    (15, 17),
)
FOOT_EDGES = ((13, 18), (18, 19), (18, 20), (10, 21), (21, 22), (21, 23))
HAND_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


def ordered_rings(edges: Sequence[tuple[int, int]]) -> list[list[int]]:
    adjacency: dict[int, set[int]] = {}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    visited: set[int] = set()
    rings: list[list[int]] = []
    for start in adjacency:
        if start in visited:
            continue
        ring = [start]
        visited.add(start)
        previous, current = -1, start
        while True:
            following = next((v for v in adjacency[current] if v != previous), None)
            if following is None or following == start or following in visited:
                break
            ring.append(following)
            visited.add(following)
            previous, current = current, following
        rings.append(ring)
    return rings


def _finite_number(value: object, subject: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{subject} must be a number")
    try:
        result = float(cast("int | float", value))
    except OverflowError as exc:
        raise ValueError(f"{subject} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{subject} must be finite")
    return result


def validate_pose_json_nesting(value: object) -> None:
    pending: list[tuple[object, int]] = [(value, 0)]
    while pending:
        current, depth = pending.pop()
        if isinstance(current, dict):
            children = cast("dict[str, object]", current).values()
        elif isinstance(current, list):
            children = cast("list[object]", current)
        else:
            continue
        if depth >= MAX_POSE_JSON_DEPTH:
            raise ValueError("pose JSON exceeds nesting bound")
        pending.extend((child, depth + 1) for child in children)


@dataclass(frozen=True)
class PoseKeypoint:
    """One 2D pose keypoint and its confidence."""

    x: float
    y: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        x = _finite_number(self.x, "keypoint x")
        y = _finite_number(self.y, "keypoint y")
        confidence = _finite_number(self.confidence, "keypoint confidence")
        if abs(x) > MAX_KEYPOINT_COORDINATE or abs(y) > MAX_KEYPOINT_COORDINATE:
            raise ValueError(
                f"keypoint coordinates cannot exceed {MAX_KEYPOINT_COORDINATE:g} in absolute value"
            )
        if not 0.0 < confidence <= 1.0:
            raise ValueError("keypoint confidence must be greater than 0 and at most 1")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "confidence", confidence)

    def to_record(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "confidence": self.confidence}


@dataclass(frozen=True)
class PoseSkeleton:
    """An ordered keypoint set with explicit topology and subject identity."""

    kind: str
    layout: str
    subject: int
    normalized: bool
    keypoints: tuple[PoseKeypoint | None, ...]
    edges: tuple[tuple[int, int], ...] = ()
    connection_sets: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in POSE_KINDS:
            raise ValueError(f"unknown pose skeleton kind: {self.kind}")
        if type(self.layout) is not str or not self.layout or len(self.layout) > 128:
            raise ValueError("pose skeleton layout must be a string of 1 to 128 characters")
        if type(self.subject) is not int or self.subject < 0:
            raise ValueError("pose skeleton subject must be a non-negative integer")
        if type(self.normalized) is not bool:
            raise TypeError("pose skeleton normalized must be a boolean")
        raw_keypoints = cast("object", self.keypoints)
        if not isinstance(raw_keypoints, Sequence) or isinstance(raw_keypoints, (str, bytes)):
            raise TypeError("pose skeleton keypoints must be a sequence")
        keypoints = tuple(cast("Sequence[object]", raw_keypoints))
        if not 1 <= len(keypoints) <= MAX_SKELETON_KEYPOINTS:
            raise ValueError(
                f"pose skeleton must contain between 1 and {MAX_SKELETON_KEYPOINTS} keypoints"
            )
        if any(point is not None and not isinstance(point, PoseKeypoint) for point in keypoints):
            raise TypeError("pose skeleton keypoints must be PoseKeypoint values or null")

        raw_edges = cast("object", self.edges)
        if not isinstance(raw_edges, Sequence) or isinstance(raw_edges, (str, bytes)):
            raise TypeError("pose skeleton edges must be a sequence")
        edge_items = cast("Sequence[object]", raw_edges)
        if len(edge_items) > MAX_SKELETON_EDGES:
            raise ValueError(f"pose skeleton cannot exceed {MAX_SKELETON_EDGES} edges")
        edges: list[tuple[int, int]] = []
        for index, raw_edge in enumerate(edge_items):
            if not isinstance(raw_edge, Sequence) or isinstance(raw_edge, (str, bytes)):
                raise TypeError(f"pose skeleton edge {index} must contain two keypoint indexes")
            edge = cast("Sequence[object]", raw_edge)
            if len(edge) != 2:
                raise TypeError(f"pose skeleton edge {index} must contain two keypoint indexes")
            if any(type(value) is not int for value in edge):
                raise TypeError(f"pose skeleton edge {index} indexes must be integers")
            start, end = cast("tuple[int, int]", tuple(edge))
            if start == end or not 0 <= start < len(keypoints) or not 0 <= end < len(keypoints):
                raise ValueError(f"pose skeleton edge {index} has invalid keypoint indexes")
            edges.append((start, end))
        if len(set(edges)) != len(edges):
            raise ValueError("pose skeleton edges must be unique")
        groups: list[tuple[str, tuple[tuple[int, int], ...]]] = []
        names: set[str] = set()
        topology = set(edges)
        for name, members in self.connection_sets:
            if type(name) is not str or not name or len(name) > 128 or name in names:
                raise ValueError("pose connection set names must be unique nonempty strings")
            selected = tuple(tuple(edge) for edge in members)
            if any(len(edge) != 2 or any(type(i) is not int for i in edge) for edge in selected):
                raise TypeError("pose connection set edges must contain two integer indexes")
            if len(set(selected)) != len(selected) or not set(selected) <= topology:
                raise ValueError("pose connection sets must contain unique skeleton edges")
            names.add(name)
            groups.append((name, cast("tuple[tuple[int, int], ...]", selected)))
        object.__setattr__(self, "keypoints", keypoints)
        object.__setattr__(self, "edges", tuple(edges))
        object.__setattr__(self, "connection_sets", tuple(sorted(groups)))

    def to_record(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "layout": self.layout,
            "subject": self.subject,
            "normalized": self.normalized,
            "keypoints": [
                point.to_record() if point is not None else None for point in self.keypoints
            ],
            "edges": [list(edge) for edge in self.edges],
            "connection_sets": {
                name: [list(edge) for edge in edges] for name, edges in self.connection_sets
            },
        }


@dataclass(frozen=True)
class Pose:
    """One frame of editable pose annotations in a declared canvas space."""

    canvas_width: int
    canvas_height: int
    skeletons: tuple[PoseSkeleton, ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("canvas width", self.canvas_width),
            ("canvas height", self.canvas_height),
        ):
            if type(value) is not int or not 1 <= value <= MAX_POSE_DIMENSION:
                raise ValueError(f"pose {name} must be between 1 and {MAX_POSE_DIMENSION}")
        raw_skeletons = cast("object", self.skeletons)
        if not isinstance(raw_skeletons, Sequence) or isinstance(raw_skeletons, (str, bytes)):
            raise TypeError("pose skeletons must be a sequence")
        skeletons = tuple(cast("Sequence[object]", raw_skeletons))
        if len(skeletons) > MAX_POSE_SKELETONS:
            raise ValueError(f"pose cannot exceed {MAX_POSE_SKELETONS} skeletons")
        if any(not isinstance(skeleton, PoseSkeleton) for skeleton in skeletons):
            raise TypeError("pose skeletons must be PoseSkeleton values")
        object.__setattr__(self, "skeletons", skeletons)

    def to_record(self) -> dict[str, object]:
        return {
            "canvas_width": self.canvas_width,
            "canvas_height": self.canvas_height,
            "skeletons": [skeleton.to_record() for skeleton in self.skeletons],
        }


def _coerce_pose_keypoint(obj: object, subject: str) -> PoseKeypoint | None:
    if obj is None or isinstance(obj, PoseKeypoint):
        return obj
    if not isinstance(obj, Mapping):
        raise TypeError(f"{subject} must be an object or null")
    record = cast("Mapping[str, object]", obj)
    if set(record) != {"x", "y", "confidence"}:
        raise ValueError(f"{subject} requires exactly x, y, and confidence")
    return PoseKeypoint(
        x=cast("float", record["x"]),
        y=cast("float", record["y"]),
        confidence=cast("float", record["confidence"]),
    )


def _coerce_pose_skeleton(obj: object, index: int) -> PoseSkeleton:
    if isinstance(obj, PoseSkeleton):
        return obj
    if not isinstance(obj, Mapping):
        raise TypeError(f"{POSE_TYPE} skeleton {index} must be an object")
    record = cast("Mapping[str, object]", obj)
    required = {"kind", "layout", "subject", "normalized", "keypoints", "edges"}
    if set(record) - {"connection_sets"} != required:
        raise ValueError(
            f"{POSE_TYPE} skeleton {index} requires exactly {', '.join(sorted(required))}"
        )
    raw_keypoints = record["keypoints"]
    if not isinstance(raw_keypoints, Sequence) or isinstance(raw_keypoints, (str, bytes)):
        raise TypeError(f"{POSE_TYPE} skeleton {index} keypoints must be an array")
    raw_edges = record["edges"]
    if not isinstance(raw_edges, Sequence) or isinstance(raw_edges, (str, bytes)):
        raise TypeError(f"{POSE_TYPE} skeleton {index} edges must be an array")
    raw_sets = record.get("connection_sets", {})
    if not isinstance(raw_sets, Mapping):
        raise TypeError(f"{POSE_TYPE} skeleton {index} connection_sets must be an object")
    return PoseSkeleton(
        kind=cast("str", record["kind"]),
        layout=cast("str", record["layout"]),
        subject=cast("int", record["subject"]),
        normalized=cast("bool", record["normalized"]),
        keypoints=tuple(
            _coerce_pose_keypoint(point, f"{POSE_TYPE} skeleton {index} keypoint {point_index}")
            for point_index, point in enumerate(cast("Sequence[object]", raw_keypoints))
        ),
        edges=tuple(cast("Sequence[tuple[int, int]]", raw_edges)),
        connection_sets=tuple(
            (name, tuple(edges))
            for name, edges in cast("Mapping[str, Sequence[tuple[int, int]]]", raw_sets).items()
        ),
    )


def _coerce_pose(obj: object) -> Pose:
    if isinstance(obj, Pose):
        return obj
    if not isinstance(obj, Mapping):
        raise TypeError(f"{POSE_TYPE} expects an object, got {type(obj).__name__}")
    record = cast("Mapping[str, object]", obj)
    if set(record) != {"canvas_width", "canvas_height", "skeletons"}:
        raise ValueError(f"{POSE_TYPE} requires exactly canvas_width, canvas_height, and skeletons")
    raw_skeletons = record["skeletons"]
    if not isinstance(raw_skeletons, Sequence) or isinstance(raw_skeletons, (str, bytes)):
        raise TypeError(f"{POSE_TYPE} skeletons must be an array")
    return Pose(
        canvas_width=cast("int", record["canvas_width"]),
        canvas_height=cast("int", record["canvas_height"]),
        skeletons=tuple(
            _coerce_pose_skeleton(skeleton, index)
            for index, skeleton in enumerate(cast("Sequence[object]", raw_skeletons))
        ),
    )


def _encode_pose(obj: object) -> bytes:
    return json.dumps(
        _coerce_pose(obj).to_record(),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _decode_pose(data: bytes) -> object:
    try:
        record = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid {POSE_TYPE} payload") from exc
    try:
        validate_pose_json_nesting(record)
    except ValueError as exc:
        raise ValueError(f"invalid {POSE_TYPE} payload") from exc
    return _coerce_pose(record)


def _validate_pose_encoded(data: bytes, _metadata: Mapping[str, object]) -> None:
    _decode_pose(data)


def _pose_meta(obj: object) -> Mapping[str, object]:
    pose = _coerce_pose(obj)
    return {
        "canvas_width": pose.canvas_width,
        "canvas_height": pose.canvas_height,
        "skeletons": len(pose.skeletons),
        "keypoints": sum(len(skeleton.keypoints) for skeleton in pose.skeletons),
    }


def register_pose_type(registry: TypeRegistry) -> None:
    if POSE_TYPE not in registry:
        registry.register(
            POSE_TYPE,
            encode=_encode_pose,
            decode=_decode_pose,
            coerce=_coerce_pose,
            meta=_pose_meta,
            validate_encoded=_validate_pose_encoded,
            asset_references_complete=True,
        )


__all__ = [
    "POSE_KINDS",
    "POSE_TYPE",
    "Pose",
    "PoseKeypoint",
    "PoseSkeleton",
    "register_pose_type",
]
