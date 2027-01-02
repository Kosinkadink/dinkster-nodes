"""Load a chosen video with optional demand-aware frame extraction."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from typing import cast

from dinkster_api.v1 import (
    VIDEO_TYPE,
    Button,
    Choice,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    MappingSource,
    Node,
    NodeSchema,
    Note,
    Option,
    Output,
    OutputRepresents,
    Record,
    ReplacementCase,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    Set,
    TypeExpr,
    Use,
    effective_video_facts,
)

from .video_edits import TRIM_FIELDS, trim_controls, trim_video
from .video_frames import (
    FIT_RULES,
    FRAME_PARAMS,
    FRAME_PRESET,
    FRAME_RULES,
    LOADER,
    SELECTION_FIELDS,
    fitted_size,
    frame_estimates,
    frame_outputs,
    window_rows,
)
from .video_load import load_frames, load_source, vhs_load_rules, video_file


def _window_replacement(source: str, prefix: str) -> ReplacementRule:
    # These inputs count converted frames. Their values and incoming wires must
    # survive fps changes, so they cannot be folded into a source trim.
    cases: list[ReplacementCase] = []
    fields = (
        "start_frame",
        "frame_count",
        "method",
        *(k for k in SELECTION_FIELDS if k not in ("pick", "fit_to")),
    )
    inputs = {"frames." + k: MappingSource.copy(prefix + k) for k in fields}
    inputs["file"] = MappingSource.copy("file" if prefix else "video")
    # Some saves omit every default selection. The file loader defaulted to
    # the whole clip, while extraction always applied its converted window.
    omitted = tuple(
        ReplacementPredicate.not_(ReplacementPredicate.value_present(prefix + key))
        for key in ("pick", "fit_to", "load_as")
    )
    if prefix:
        cases.append(
            ReplacementCase.build(
                LOADER,
                when=ReplacementPredicate.all_of(
                    ReplacementPredicate.any_of(
                        ReplacementPredicate.value_equals("frames", "off"),
                        ReplacementPredicate.not_(ReplacementPredicate.value_present("frames")),
                    ),
                    *omitted,
                ),
                inputs=inputs,
                outputs={"video": "video"},
                slot_variants={"unit": "time", "frames": "off"},
            )
        )
    cases.append(
        ReplacementCase.build(
            LOADER,
            when=ReplacementPredicate.all_of(*omitted),
            inputs=inputs,
            outputs={
                "video": "video",
                **{"frames." + k: prefix + k for k in ("images", "audio", "fps", "frame_count")},
            },
            slot_variants={**FRAME_PRESET, "frames": "window"},
        )
    )
    for fit, pick, output, mode in product(
        (*FIT_RULES, "custom"),
        ("every-frame", "every-nth", "random", "evenly-spaced"),
        ("images", "latent"),
        ("on", "off") if prefix else ("on",),
    ):
        # The editor expands the first fit to keep even dormant settings.
        # Compiled graphs only carry active inputs and need explicit variants.
        if mode == "off" and fit != "nothing":
            continue
        choices = {"pick": pick, "fit_to": fit, "load_as": output}
        conditions = [ReplacementPredicate.value_equals(prefix + k, v) for k, v in choices.items()]
        if prefix:
            conditions.append(ReplacementPredicate.value_equals("frames", mode))
        pins = ("audio", "fps", "frame_count", "load_as.latent" if output == "latent" else "images")
        cases.append(
            ReplacementCase.build(
                LOADER,
                when=ReplacementPredicate.all_of(*conditions),
                slot_variants={
                    "unit": "time",
                    "frames": "window" if mode == "on" else "off",
                    **{"frames." + k: v for k, v in choices.items()},
                },
                inputs={
                    **{
                        key: mapping
                        for key, mapping in inputs.items()
                        if fit in ("nothing", "custom") or not key.startswith("frames.fit_to.")
                    },
                    **(
                        {"frames.load_as.vae": MappingSource.copy(prefix + "load_as.vae")}
                        if output == "latent"
                        else {}
                    ),
                },
                outputs={
                    "video": "video",
                    **{"frames." + k: prefix + k for k in pins if mode == "on"},
                },
            )
        )
    if prefix:
        # An execution graph with extraction disabled consumes just the file.
        cases.append(
            ReplacementCase.build(
                LOADER,
                when=ReplacementPredicate.value_equals("frames", "off"),
                inputs={"file": MappingSource.copy("file")},
                outputs={"video": "video"},
                slot_variants={"unit": "time", "frames": "off"},
            )
        )
    return ReplacementRule(source, cases=tuple(cases))


class LoadVideoPreview(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        load_as, *pins = frame_outputs()
        width, height = fitted_size("file")
        resized = f"({width} != width(file) or {height} != height(file))"

        def outputs(*, whole: bool) -> tuple[Note, Note, Section]:
            w, h = ("width(file)", "height(file)") if whole else (width, height)
            choice = Use("load_as", required=False, default=None) if whole else Use("load_as")
            return (
                Note(
                    "result",
                    Formula(
                        f"str({w}) + ' x ' + str({h}) + ' / ' + "
                        "('~' + str(fitted_frame_count) if known(fitted_frame_count) else '?') + "
                        "' frames / ' + ('?' if not known(selected_fps) else "
                        "fixed(selected_fps, 0) if selected_fps == round(selected_fps) "
                        "else fixed(selected_fps, 2)) "
                        "+ ' fps'"
                    ),
                    unknown="Output unknown",
                ),
                Note(
                    "format_hint",
                    Formula(
                        "('latent' if load_as == 'latent' else 'images') + ', audio, fps, count'"
                    ),
                ),
                Section("more", label="More Outputs", collapsed=True, rows=(choice, *pins)),
            )

        def selection(*, window: bool) -> tuple[Note, Section]:
            summary = (
                "('Stride ' + str(pick.nth) if pick == 'every-nth' else "
                "'Random ' + str(pick.count) if pick == 'random' else "
                "'Evenly spaced ' + str(pick.count) if pick == 'evenly-spaced' else '')"
            )
            rate = "(fixed(fps, 0) if fps == round(fps) else fixed(fps, 2)) + ' fps'"
            hint = (
                "'Range at ' + " + rate
                if window
                else f"({summary} if pick != 'every-frame' else {rate} if fps > 0 else '')"
                " + ((' / ' if pick != 'every-frame' or fps > 0 else '') + 'max ' "
                "+ str(max_output_frames) if max_output_frames > 0 else '')"
            )
            controls: tuple[Use | Section, ...] = (
                (
                    Section(
                        "range",
                        label="Frame Range at Selected FPS",
                        rows=(Use("start_frame"), Use("frame_count")),
                    ),
                    Use("pick"),
                )
                if window
                else (Use("pick"), Use("max_output_frames"))
            )
            return (
                Note(
                    "selection_hint",
                    Formula(hint),
                    unknown="Range at selected FPS" if window else "Pending",
                ),
                Section(
                    "selection",
                    label="Frame Selection",
                    collapsed=not window,
                    rows=(
                        Use("fps"),
                        *controls,
                        Note(
                            "selection_result",
                            Formula(
                                "(str(cut_frames) + ' -> ' "
                                "if cut_frames != available_frames else '') "
                                "+ (str(available_frames) + ' -> ' "
                                "if available_frames != selected_frames else '') + "
                                "(str(ceil(available_frames / pick.nth)) + ' -> ' "
                                "if pick == 'every-nth' and ceil(available_frames / pick.nth) "
                                "!= selected_frames and pick.nth > 1 else '') "
                                "+ str(selected_frames) + ' frames'"
                            ),
                            unknown="Frame count unknown",
                        ),
                    ),
                ),
            )

        fit_result = Note(
            "fit_result",
            Formula(
                "str(width(file)) + ' x ' + str(height(file)) + ' -> ' + "
                f"str({width}) + ' x ' + str({height}) + ', ' + "
                "str(selected_frames) + ' -> ' + str(fitted_frame_count) + ' frames'"
            ),
            visible=Formula("fit_to != 'nothing'"),
            unknown="Model fit available after running",
        )
        adjustments = (
            Note(
                "fit_hint",
                Formula(
                    f"('custom size' if {resized} else '') if fit_to == 'nothing' "
                    "else fit_to + ' / ' + ('pending' if not known(fitted_frame_count) "
                    "or not known(width(file)) or not known(height(file)) else "
                    "str(selected_frames) + ' -> ' + str(fitted_frame_count) + ' frames' "
                    f"if selected_frames != fitted_frame_count else 'size' if {resized} "
                    "else 'unchanged')"
                ),
                unknown="Pending",
            ),
            Section(
                "resize",
                label="Resize",
                collapsed=True,
                rows=(Use("width"), Use("height"), Use("method"), Use("fit_to"), fit_result),
            ),
            *outputs(whole=False),
        )
        cut_frames = Formula(
            "(frames(file) if unit.start_frame == 0 and unit.frame_count == 0 else "
            "min(max(1, round(duration(file) * fps(file)) - unit.start_frame), "
            "unit.frame_count if unit.frame_count > 0 else round(duration(file) * fps(file)))) "
            "if unit == 'frames' else "
            "frames(file) if unit.start_time == 0 and unit.duration == 0 else "
            # A time range keeps timestamps in [start, end), not ceil(length * fps).
            "max(0, (min(frames(file), ceil(fps(file) * (cut_start + unit.duration))) "
            "if unit.duration > 0 else frames(file)) - ceil(fps(file) * cut_start))"
        )
        schema = NodeSchema(
            node_type=LOADER,
            display_name="Load Video",
            category="video",
            derived={
                "cut_start": Formula(
                    "max(0, duration(file) + unit.start_time) if unit.start_time < 0 "
                    "else unit.start_time"
                ),
                "cut_frames": cut_frames,
                **frame_estimates("file", "frames."),
            },
            search_terms=(
                "trim",
                "frame selection",
                "sampling",
                "video file",
                "Load Video (Preview)",
                "VHS_LoadVideo",
                "VHS_LoadVideoPath",
                "LoadVideo",
            ),
            replacements=(
                *vhs_load_rules(),
                *FRAME_RULES,
                ReplacementRule(
                    "LoadVideo",
                    cases=(
                        ReplacementCase.build(
                            LOADER,
                            slot_variants=FRAME_PRESET,
                            inputs={"file": MappingSource.copy("file")},
                            outputs={"video": "VIDEO"},
                        ),
                    ),
                ),
                _window_replacement("dinkster.video.load_video", "frames."),
                _window_replacement("dinkster.video.get_video_frames", ""),
                ReplacementRule(
                    "GetVideoFrames",
                    preset_name="Get Video Frames",
                    preset_category="video",
                    preset_search_terms=(
                        "video to images",
                        "GetVideoComponents",
                        "SampleVideoFrame",
                    ),
                    source_body=(),
                    cases=(
                        ReplacementCase.build(
                            LOADER,
                            slot_variants=FRAME_PRESET,
                        ),
                    ),
                ),
            ),
            body=(
                video_file(),
                Editor(
                    "picture",
                    CustomWidgetDescriptor(
                        "TRIM",
                        {
                            "unfolded": True,
                            "compactPreset": "GetVideoFrames",
                            "compactPresetOpenSections": ["frames.selection", "frames.more"],
                            "hiddenChoices": ["frames"],
                            "restoreChoiceOptions": {
                                "frames": {"window": ["frames.start_frame", "frames.frame_count"]}
                            },
                            "sectionPresentation": {
                                "trim": {"summaryNote": "range"},
                                "frames.selection": {"summaryNote": "frames.selection_hint"},
                                "frames.resize": {"summaryNote": "frames.fit_hint"},
                                "frames.more": {
                                    "connectedPorts": True,
                                    "summaryNote": "frames.format_hint",
                                },
                            },
                            "prominentNote": "frames.result",
                            "prominentOutput": "video",
                            "replacementChoices": {
                                "dinkster.video.load_video": {"frames.fit_to": "frames.fit_to"},
                                "dinkster.video.get_video_frames": {"frames.fit_to": "fit_to"},
                            },
                            "fromInputs": True,
                            "videoEdits": True,
                            "singleRange": True,
                            **FRAME_PARAMS,
                        },
                        reads={
                            "video": "file",
                            "frames.start_frame": "frames.start_frame",
                            "frames.frame_count": "frames.frame_count",
                            "frames.max_output_frames": "frames.max_output_frames",
                            **{f"frames.{name}": f"frames.{name}" for name in SELECTION_FIELDS},
                        },
                        writes=TRIM_FIELDS,
                    ),
                ),
                Note(
                    "range",
                    Formula(
                        "str(cut_frames) + ' frames' if unit == 'frames' else "
                        "fixed(cut_start, 2) + ' - ' + fixed(min(duration(file), "
                        "cut_start + unit.duration) "
                        "if unit.duration > 0 else duration(file), 2) + ' s'"
                    ),
                    visible=Formula(
                        "unit.start_frame != 0 or unit.frame_count != 0 if unit == 'frames' "
                        "else unit.start_time != 0 or unit.duration != 0"
                    ),
                    unknown="Unknown range",
                ),
                Section("trim", label="Trim", collapsed=True, rows=trim_controls()),
                Note(
                    "disabled",
                    "Saved frame edits are inactive.",
                    visible=Formula("frames == 'off'"),
                ),
                Button(
                    "restore",
                    "restore frame and resize controls",
                    (Set("frames", "on"),),
                    visible=Formula("frames == 'off'"),
                    tooltip="Apply the saved frame selection and resize settings.",
                ),
                Choice(
                    "frames",
                    label="Frame Selection",
                    default="on",
                    shared=(*window_rows("file"), load_as),
                    options=(
                        # Saved whole-file graphs have no nested load_as selection.
                        Option("off", rows=outputs(whole=True)),
                        Option("on", rows=(*selection(window=False), *adjustments)),
                        Option("window", rows=(*selection(window=True), *adjustments)),
                    ),
                ),
                Output(
                    "video",
                    TypeExpr.concrete(VIDEO_TYPE),
                    preview=True,
                    represents=OutputRepresents(input="file", rendition="video"),
                ),
            ),
        )
        return schema

    @classmethod
    def execute(
        cls,
        *,
        file: object,
        frames: Record | None = None,
        unit: Record | None = None,
        strict_duration: bool = False,
    ) -> Mapping[str, object]:
        value = load_source(file)
        if unit is not None:
            by_frame = unit.key == "frames"
            start = unit.get("start_frame" if by_frame else "start_time", 0)
            length = unit.get("frame_count" if by_frame else "duration", 0)
            facts = effective_video_facts(value)
            extent = facts["frame_count" if by_frame else "duration"]
            if by_frame and facts["frame_count_kind"] == "estimated":
                extent = None
            if start or (length and (extent is None or length != float(cast(float, extent)))):
                value = trim_video(value, unit, strict_duration)
        return cls.outputs(
            **load_frames(value, frames if frames is not None else Record("off", {}))
        )
