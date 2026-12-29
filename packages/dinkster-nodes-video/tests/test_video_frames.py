"""A frame window yields the same selected pictures in its video and images."""

from fractions import Fraction
from io import BytesIO
from pathlib import Path

import av
import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    ABSENT,
    Formula,
    Record,
    Set,
    SlotValue,
    assemble_video,
    disassemble_video,
    edit_video,
    effective_video_facts,
    image_input,
    initialize_inference_process,
    video_from_source,
)
from dinkster_image.crop import Crop
from dinkster_schema.automatic import work_out_automatic
from dinkster_schema.execution import use_needed_outputs
from dinkster_schema.formula import FormulaScope, FormulaValues, parse_formula
from dinkster_schema.reporting import use_reporter
from dinkster_video.video_edits import TrimVideo
from dinkster_video.video_frames import GetVideoFrames, fit_rows
from dinkster_video.video_load import LoadVideo
from PIL import Image


def test_custom_fit_starts_from_the_last_named_rule() -> None:
    fields = ("fit_to.size_multiple", "fit_to.frame_step", "fit_to.frame_extra")
    scope = FormulaScope(names={"fit_to": "text", **dict.fromkeys(fields, "int")}, in_on_edit=True)
    edited = (20, 9, 2)
    for previous, expected in (
        ("MiniMax H3", (32, 17, 5)),
        ("nothing", edited),
        ("Mochi", (16, 6, 1)),
    ):
        values: dict[str, object] = {"fit_to": "custom", **dict(zip(fields, edited, strict=True))}
        before = FormulaValues(values={"fit_to": previous})
        for step in fit_rows()[0].on_edit:
            assert isinstance(step, Set) and isinstance(step.value, Formula)
            values[step.field] = parse_formula(step.value.text, scope).evaluate(
                FormulaValues(values=values, previous=before)
            )
        assert tuple(values[field] for field in fields) == expected


def test_fit_rule_follows_selection_and_trims_the_end() -> None:
    images = np.broadcast_to(
        np.arange(50, dtype=np.uint8)[:, None, None, None] * 4, (50, 20, 28, 3)
    ).copy()
    source = assemble_video(images, fps=10)
    result = GetVideoFrames.execute(video=source, fit_to=Record("Wan", {}))
    assert result["images"].shape == (49, 24, 32, 3)
    np.testing.assert_array_equal(
        image_input(result["images"])[:, 0, 0, 0], np.arange(49, dtype=np.float32) * 4 / 255
    )
    selected = GetVideoFrames.execute(
        video=source,
        start_frame=2,
        frame_count=12,
        pick=Record("every-nth", {"nth": 2}),
        fit_to=Record("custom", {"size_multiple": 7, "frame_step": 5, "frame_extra": 3}),
    )
    assert selected["images"].shape == (8, 21, 28, 3)
    np.testing.assert_array_equal(
        image_input(selected["images"])[:, 0, 0, 0], np.arange(2, 18, 2, dtype=np.float32) * 4 / 255
    )
    assert selected["frame_count"] == 8
    with pytest.raises(ValueError, match=r"^The video has too few frames for this rule\.$"):
        GetVideoFrames.execute(video=source, frame_count=4, fit_to=Record("MiniMax H3", {}))


def test_load_video_automatic_window_uses_rate_before_stride_and_defers_wired_size() -> None:
    schema = LoadVideo.define_schema()
    choices = {
        "frames": "on",
        "frames.pick": "every-nth",
        "frames.fit_to": "nothing",
        "frames.load_as": "images",
    }
    values: dict[str, object] = {
        "file": {"digest": "clip"},
        "frames.start_frame": 3,
        "frames.pick.nth": 4,
    }
    facts = {"clip": {"width": 70, "height": 46, "frames": 60, "fps": 30.0}}
    for rate, expected in ((None, 15), (15.0, 7)):
        if rate is not None:
            values["frames.fps"] = rate
        auto = work_out_automatic(schema.body, values, {}, choices, file_facts=facts)
        assert auto["frames.frame_count"].value == expected
        assert (auto["frames.width"].value, auto["frames.height"].value) == (70, 46)
        if rate is None:
            assert auto["frames.fps"].value == 30.0
    wired = work_out_automatic(
        schema.body, values, {}, choices, file_facts=facts, linked=lambda v: v is values["file"]
    )
    for side in ("frames.width", "frames.height"):
        assert wired[side].worked_out and wired[side].value == 0


def test_load_video_samples_the_cut_and_preserves_the_cropped_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(tmp_path))
    schema = LoadVideo.define_schema()
    choices = {
        "trim": "on",
        "trim.unit": "frames",
        "crop": "on",
        "crop.set_by": "edges",
        "frames": "on",
        "frames.pick": "every-nth",
        "frames.fit_to": "nothing",
        "frames.load_as": "images",
    }
    auto = work_out_automatic(
        schema.body,
        {
            "file": {"digest": "clip"},
            "trim.unit.start_frame": 22500,
            "trim.unit.frame_count": 300,
            "frames.pick.nth": 3,
        },
        {},
        choices,
        derived=schema.derived,
        file_facts={"clip": {"width": 1920, "height": 1080, "frames": 45000, "fps": 30.0}},
    )
    assert auto["frames.frame_count"].value == 100
    assert auto["frames.width"].value == auto["frames.height"].value == 0

    pixels = np.arange(12 * 8 * 10 * 3).reshape(12, 8, 10, 3).astype(np.uint8)
    waveform = np.arange(16000, dtype=np.float32).reshape(1, 1, -1) / 16000
    source = assemble_video(pixels, fps=6, audio={"waveform": waveform, "sample_rate": 8000})
    unit = Record("frames", {"start_frame": 2, "frame_count": 6})
    edges = Record("edges", {"left": 3, "bottom": 2})
    pick = Record("every-nth", {"nth": 3})
    trimmed = TrimVideo.execute(video=source, unit=unit)["video"]
    cropped = Crop.execute(input=SlotValue("video", trimmed), set_by=edges)["result_kind"]["result"]
    expected = GetVideoFrames.execute(video=cropped, pick=pick)
    result = LoadVideo.execute(
        file=source,
        trim=Record("on", {"unit": unit}),
        crop=Record("on", {"set_by": edges}),
        frames=Record("on", {"pick": pick}),
    )
    frames = result["frames"]
    assert (frames["frame_count"], frames["fps"]) == (2, 2)
    np.testing.assert_array_equal(image_input(frames["images"]), image_input(expected["images"]))
    np.testing.assert_array_equal(frames["audio"]["waveform"], expected["audio"]["waveform"])
    assert frames["audio"]["waveform"].shape[-1] == 8000
    assert frames["images"].shape == (2, 6, 6, 3)
    np.testing.assert_array_equal(
        image_input(disassemble_video(result["video"])["images"]), image_input(expected["images"])
    )


def test_load_video_dispatches_the_selected_resize_kernel() -> None:
    pixels = np.arange(16 * 24 * 3).reshape(1, 16, 24, 3).astype(np.uint8)
    video = assemble_video(pixels, fps=6)
    for method in ("nearest-exact", "bilinear", "bicubic", "area", "lanczos", "bicubic (ffmpeg)"):
        result = LoadVideo.execute(
            file=video, frames=Record("on", {"height": 10, "method": method})
        )
        resize = {"width": 15, "height": 10, "fit": "crop", "method": method}
        if method == "bicubic (ffmpeg)":
            resize.update(method="bicubic", kernel="ffmpeg")
        expected = disassemble_video(edit_video(video, {"resize": resize}))["images"]
        np.testing.assert_array_equal(
            image_input(result["frames"]["images"]), image_input(expected)
        )
        assert result["frames"]["audio"] is ABSENT


def test_load_video_keeps_audio_on_the_window_clock_before_sampling() -> None:
    pixels = np.broadcast_to(
        np.arange(12, dtype=np.float32)[:, None, None, None] / 12, (12, 8, 10, 3)
    ).copy()
    waveform = np.arange(12000, dtype=np.float32).reshape(1, 1, -1) / 12000
    source = assemble_video(pixels, fps=6, audio={"waveform": waveform, "sample_rate": 6000})
    for pick, cap, rate, indices, end in (
        (Record("every-frame", {}), 6, 6, [2, 3, 4, 5, 6, 7], 8000),
        (Record("every-nth", {"nth": 2}), 3, 3, [2, 4, 6], 8000),
        (Record("every-nth", {"nth": 2}), 0, 3, [2, 4, 6, 8, 10], 12000),
        (Record("evenly-spaced", {"count": 3}), 6, 3, [2, 4, 7], 8000),
        (Record("random", {"count": 3, "seed": 5}), 6, 3, [4, 6, 7], 8000),
    ):
        window = Record("on", {"start_frame": 2, "frame_count": cap, "pick": pick})
        result = LoadVideo.execute(file=source, frames=window)
        frames = result["frames"]
        assert (frames["fps"], frames["frame_count"]) == (rate, len(indices))
        np.testing.assert_array_equal(frames["images"], pixels[indices])
        np.testing.assert_array_equal(disassemble_video(result["video"])["images"], pixels[indices])
        assert frames["audio"]["sample_rate"] == 6000
        np.testing.assert_array_equal(frames["audio"]["waveform"], waveform[..., 2000:end])


def test_get_video_frames_selects_window_and_omits_unused_images() -> None:
    images = np.broadcast_to(
        np.arange(12, dtype=np.float32)[:, None, None, None] / 12, (12, 8, 10, 3)
    ).copy()
    source = assemble_video(images, fps=6)
    for pick, indices, rate in (
        (Record("every-frame", {}), [2, 3, 4, 5, 6, 7], 6.0),
        (Record("every-nth", {"nth": 1}), [2, 3, 4, 5, 6, 7], 6.0),
        (Record("every-nth", {"nth": 2}), [2, 4, 6, 8, 10], 3.0),
        (Record("evenly-spaced", {"count": 3}), [2, 4, 7], 3.0),
        (Record("evenly-spaced", {"count": 1}), [5], 1.0),
        (Record("random", {"count": 3, "seed": 5}), [4, 6, 7], 3.0),
    ):
        result = GetVideoFrames.execute(video=source, start_frame=2, frame_count=6, pick=pick)
        np.testing.assert_array_equal(result["images"], images[indices])
        np.testing.assert_array_equal(disassemble_video(result["video"])["images"], images[indices])
        assert (result["frame_count"], result["fps"]) == (len(indices), rate)
    result = GetVideoFrames.execute(
        video=source, start_frame=1, frame_count=3, pick=Record("every-nth", {"nth": 2})
    )
    np.testing.assert_array_equal(result["images"], images[[1, 3, 5]])
    result = GetVideoFrames.execute(
        video=source, start_frame=1, frame_count=3, pick=Record("every-nth", {"nth": 2}), fps=3
    )
    np.testing.assert_array_equal(result["images"], images[[2, 6, 10]])
    picture = np.broadcast_to(
        np.arange(10, dtype=np.uint8)[None, None, :, None] * 20, (1, 8, 10, 3)
    ).copy()
    sized_source = assemble_video(picture, fps=6)
    cropped = GetVideoFrames.execute(video=sized_source, width=6, height=8)
    np.testing.assert_array_equal(image_input(cropped["images"]), image_input(picture[:, :, 2:8]))
    for width, height in ((20, 0), (0, 16)):
        resized = GetVideoFrames.execute(video=sized_source, width=width, height=height)
        assert resized["images"].shape == (1, 16, 20, 3)
        resized_facts = effective_video_facts(resized["video"])
        assert (resized_facts["width"], resized_facts["height"]) == (20, 16)
    with use_needed_outputs(("video", "fps", "frame_count")):
        result = GetVideoFrames.execute(video=source, start_frame=3, frame_count=5)
    assert set(result) == {"video", "fps", "frame_count"}
    assert (result["fps"], result["frame_count"]) == (6.0, 5)
    assert effective_video_facts(result["video"])["duration"] == Fraction(5, 6)
    encoded = BytesIO()
    with av.open(encoded, "w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=7)
        stream.width, stream.height, stream.pix_fmt = 14, 8, "bgr0"
        for index in range(17):
            frame = av.VideoFrame.from_ndarray(
                np.full((8, 14, 3), index * 13, dtype=np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = index, Fraction(1, 7)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    video = video_from_source(encoded.getvalue())
    warnings = []
    with use_reporter(lambda name, data, blob: warnings.append(data) if name == "log" else None):
        decoded = GetVideoFrames.execute(video=video, start_frame=15, frame_count=8)
    assert decoded["frame_count"] == 2
    np.testing.assert_array_equal(
        image_input(decoded["images"])[:, 0, 0, 0], np.array([195, 208], dtype=np.float32) / 255
    )
    assert not warnings
    with use_reporter(lambda name, data, blob: warnings.append(data) if name == "log" else None):
        with use_needed_outputs(("video", "fps", "frame_count")):
            metadata = GetVideoFrames.execute(video=video, start_frame=15, frame_count=8)
    assert metadata["frame_count"] == 3
    assert warnings[0]["level"] == "warning"
    assert warnings[0]["code"] == "video.estimated_timing"
    assert "estimated and may be slightly off" in warnings[0]["message"]
    for last_source, start, expected, estimated in ((source, 11, 1, False), (video, 16, 2, True)):
        warnings.clear()
        with use_reporter(
            lambda name, data, blob: warnings.append(data) if name == "log" else None
        ):
            with use_needed_outputs(("video", "fps", "frame_count")):
                metadata = GetVideoFrames.execute(
                    video=last_source, start_frame=start, frame_count=8
                )
        assert metadata["frame_count"] == expected
        assert len(warnings) == int(estimated)
        if estimated:
            assert warnings[0]["code"] == "video.estimated_timing"
        decoded = GetVideoFrames.execute(video=last_source, start_frame=start, frame_count=8)
        assert decoded["frame_count"] == 1


@pytest.mark.parametrize(
    "width,height,fit,size,crop,indices",
    (
        (44, 0, "nothing", (44, 29), (0, 0, 70, 46), list(range(1, 31, 3))),
        (34, 30, "Wan", (32, 32), (12, 0, 58, 46), list(range(1, 28, 3))),
    ),
)
def test_load_video_resizes_once_after_sizing_and_model_rounding(
    width: int,
    height: int,
    fit: str,
    size: tuple[int, int],
    crop: tuple[int, int, int, int],
    indices: list[int],
) -> None:
    y, x = np.indices((46, 70))
    pixels = np.stack(
        [
            np.stack(
                ((x * 13 + i * 19) % 256, (y * 29 + i * 7) % 256, ((x + y) * 37 + i * 11) % 256),
                axis=-1,
            )
            for i in range(37)
        ]
    ).astype(np.uint8)
    video = assemble_video(pixels, fps=12)
    result = LoadVideo.execute(
        file=video,
        frames=Record(
            "on",
            {
                "width": width,
                "height": height,
                "fit_to": Record(fit, {}),
                "method": "lanczos",
                "start_frame": 1,
                "frame_count": 10,
                "pick": Record("every-nth", {"nth": 3}),
            },
        ),
    )
    expected = (
        np.stack(
            [
                np.array(
                    Image.fromarray(pixels[i]).crop(crop).resize(size, Image.Resampling.LANCZOS)
                )
                for i in indices
            ]
        ).astype(np.float32)
        / 255
    )
    np.testing.assert_array_equal(image_input(result["frames"]["images"]), expected)
    np.testing.assert_array_equal(
        image_input(disassemble_video(result["video"])["images"]), expected
    )
    assert (result["frames"]["frame_count"], result["frames"]["fps"]) == (len(indices), 4.0)
    assert (video["probe"]["width"], video["probe"]["height"], video["probe"]["frame_count"]) == (
        70,
        46,
        37,
    )


@pytest.mark.parametrize("dtype,maximum", [(np.float32, 1), (np.uint8, 255), (np.uint16, 65535)])
def test_latent_mode_encodes_the_selected_clip_without_returning_pictures(
    dtype: type, maximum: int
) -> None:
    initialize_inference_process()
    from dinkster_inference.sd import VAE

    vae = VAE(sd={"pixel_space_vae": torch.tensor(1.0)}, device=torch.device("cpu"))
    values = np.arange(11 * 6 * 8 * 3).reshape(11, 6, 8, 3)
    pixels = (
        (values / 1700).astype(dtype)
        if maximum == 1
        else ((values * 37) % (maximum + 1)).astype(dtype)
    )
    video = assemble_video(pixels, fps=12)
    window = {
        "start_frame": 1,
        "frame_count": 4,
        "pick": Record("every-nth", {"nth": 2}),
        "load_as": Record("latent", {"vae": vae}),
    }
    expected = (
        torch.from_numpy(pixels[[1, 3, 5, 7]].astype(np.float32) / maximum).movedim(-1, 1) * 2 - 1
    )
    for loader in (LoadVideo, GetVideoFrames):
        prefix = "frames." if loader is LoadVideo else ""
        for needed in (None, (prefix + "load_as.latent",)):
            with use_needed_outputs(needed):
                if loader is LoadVideo:
                    result = loader.execute(file=video, frames=Record("on", window))["frames"]
                else:
                    result = loader.execute(video=video, **window)
            latent = result["load_as"]["latent"]
            torch.testing.assert_close(latent["samples"], expected, rtol=0, atol=0)
            assert latent["downscale_ratio_spacial"] == 1
            assert result.get("images", ABSENT) is ABSENT
