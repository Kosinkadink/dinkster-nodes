"""Apache-2.0 NVIDIA RTX effect algorithms adapted from the source named in NOTICE."""

from __future__ import annotations

import importlib
import math
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, cast

from dinkster_api.v1 import Record, initialize_inference_process

MAX_BATCH_PIXELS = 1024 * 1024 * 16


def _runtime() -> tuple[Any, Any, Any, int]:
    try:
        nvvfx = importlib.import_module("nvvfx")
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "NVIDIA RTX video effects cannot run because the NVIDIA Video Effects library "
            "could not be loaded. Install nvidia-vfx 0.2 or later from NVIDIA's Python "
            "package channel in this pack's environment on supported Windows or Linux, "
            "and check the NVIDIA driver installation."
        ) from error
    initialize_inference_process()
    torch = importlib.import_module("torch")
    management = importlib.import_module("dinkster_inference.model_management")
    device = management.get_torch_device()
    if device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError(
            "NVIDIA RTX video effects need an NVIDIA RTX graphics card and CUDA-enabled "
            "PyTorch. They cannot run on the CPU, Apple graphics, AMD or Intel graphics."
        )
    index = device.index if device.index is not None else torch.cuda.current_device()
    return torch, nvvfx, device, index


@contextmanager
def _effect_errors(nvvfx: Any) -> Generator[None]:
    try:
        yield
    except nvvfx.NvVFXError as error:
        raise RuntimeError(
            "The NVIDIA video effect could not run. It needs a supported NVIDIA RTX "
            "graphics card, a compatible NVIDIA driver, and enough free graphics memory. "
            "Frame generation requires RTX 40 series or later. "
            f"NVIDIA reported: {error}"
        ) from error


def _pack_rgb10a2(torch: Any, image: Any) -> Any:
    rgb = image.clamp(0.0, 1.0).mul(1023.0).round().to(torch.int32)
    packed = rgb[..., 0] | (rgb[..., 1] << 10) | (rgb[..., 2] << 20) | -1073741824
    return packed.view(torch.uint32).contiguous()


def _unpack_rgb10a2(torch: Any, packed: Any) -> Any:
    packed = packed.view(torch.int32)
    red = packed.bitwise_and(0x3FF)
    green = packed.bitwise_right_shift(10).bitwise_and(0x3FF)
    blue = packed.bitwise_right_shift(20).bitwise_and(0x3FF)
    return torch.stack((red, green, blue), dim=-1).to(torch.float32).div_(1023.0)


def _pq_to_hlg(torch: Any, image: Any, peak_luminance: float) -> Any:
    pq = image.clamp(0.0, 1.0).pow(1.0 / (2523 / 4096 * 128))
    display_light = (
        (pq.sub(3424 / 4096).clamp_min(0.0) / (2413 / 4096 * 32 - 2392 / 4096 * 32 * pq))
        ** (1.0 / (2610 / 16384))
    ) * 10000.0
    display_light.clamp_(max=peak_luminance)
    display_luminance = (
        0.2627 * display_light[..., 0]
        + 0.6780 * display_light[..., 1]
        + 0.0593 * display_light[..., 2]
    )
    system_gamma = 1.2 + 0.42 * math.log10(peak_luminance / 1000.0)
    luminance_ratio = (display_luminance / peak_luminance).clamp_min(
        torch.finfo(display_light.dtype).eps
    )
    scene_light = (display_light / peak_luminance) * luminance_ratio.unsqueeze(-1).pow(
        (1.0 - system_gamma) / system_gamma
    )
    scene_light.clamp_(0.0, 1.0)
    low = torch.sqrt(3.0 * scene_light)
    a = 0.17883277
    b = 1 - 4 * a
    c = 0.5 - a * math.log(4 * a)
    high = a * torch.log((12.0 * scene_light - b).clamp_min(torch.finfo(scene_light.dtype).eps)) + c
    return torch.where(scene_light <= 1.0 / 12.0, low, high)


def _prepare(torch: Any, image: Any, device: Any, packed: bool) -> Any:
    image = image.to(device=device, dtype=torch.float32)
    return _pack_rgb10a2(torch, image) if packed else image.movedim(-1, 0).contiguous()


def _copy_output(torch: Any, dlpack: Any, destination: Any, packed: bool) -> None:
    # SDK-owned buffers are reused on the next run and freed when the effect closes.
    output = torch.from_dlpack(dlpack).clone()
    output = _unpack_rgb10a2(torch, output) if packed else output.movedim(0, -1)
    destination.copy_(output)


def super_resolution(
    images: Any,
    resize: Record,
    quality: str,
    strength: float,
    image_encoding: str,
) -> Any:
    torch, nvvfx, device, device_index = _runtime()
    alpha = images[..., 3:4] if images.shape[-1] > 3 else None
    images = images[..., :3]
    batch_count, height, width, channels = images.shape
    if resize.key == "scale by multiplier":
        output_width = int(width * resize["scale"])
        output_height = int(height * resize["scale"])
    elif resize.key == "target dimensions":
        output_width = cast(int, resize["width"])
        output_height = cast(int, resize["height"])
    else:
        raise ValueError(f"Unsupported resize: {resize.key}")
    if quality.startswith(("DENOISE_", "DEBLUR_")):
        output_width, output_height = width, height
    else:
        output_width = max(8, round(output_width / 8) * 8)
        output_height = max(8, round(output_height / 8) * 8)
    output = torch.empty(
        (batch_count, output_height, output_width, channels),
        device=images.device,
        dtype=images.dtype,
    )
    batch_size = max(1, MAX_BATCH_PIXELS // (output_width * output_height))
    packed = image_encoding == "10-bit RGB (RGB10A2)"
    with (
        _effect_errors(nvvfx),
        torch.cuda.device(device),
        nvvfx.VideoSuperRes(
            quality=nvvfx.QualityLevel[quality],
            strength=strength,
            device=device_index,
            image_encoding=nvvfx.ImageEncoding.RGB10A2 if packed else nvvfx.ImageEncoding.RGB8,
        ) as effect,
    ):
        effect.output_width = output_width
        effect.output_height = output_height
        effect.load()
        for start in range(0, images.shape[0], batch_size):
            batch = images[start : start + batch_size].to(device=device, dtype=torch.float32)
            batch = _pack_rgb10a2(torch, batch) if packed else batch.movedim(-1, 1).contiguous()
            for index, frame in enumerate(batch):
                _copy_output(torch, effect.run(frame).image, output[start + index], packed)
    if alpha is not None:
        functional = importlib.import_module("torch.nn.functional")
        upscaled_alpha = functional.interpolate(
            alpha.movedim(-1, 1),
            size=(output_height, output_width),
            mode="bilinear",
            align_corners=False,
        ).movedim(1, -1)
        output = torch.cat((output, upscaled_alpha), dim=-1)
    return output


def hdr(
    images: Any,
    contrast: int,
    saturation: int,
    middle_gray: int,
    luminance: int,
    debanding: bool,
    output_colorspace: str,
) -> Any:
    torch, nvvfx, device, device_index = _runtime()
    alpha = images[..., 3:4] if images.shape[-1] > 3 else None
    images = images[..., :3]
    output = torch.empty(images.shape, device=images.device, dtype=torch.float32)
    with (
        _effect_errors(nvvfx),
        torch.cuda.device(device),
        nvvfx.TrueHDR(
            contrast=contrast,
            saturation=saturation,
            middle_gray=middle_gray,
            luminance=luminance,
            debanding_off=int(not debanding),
            device=device_index,
        ) as effect,
    ):
        effect.load()
        for index, image in enumerate(images):
            result = effect.run(_prepare(torch, image, device, False))
            hdr_image = _unpack_rgb10a2(torch, torch.from_dlpack(result.image).clone())
            if output_colorspace == "HDR":
                hdr_image = _pq_to_hlg(torch, hdr_image, luminance)
            output[index].copy_(hdr_image)
    if alpha is not None:
        output = torch.cat((output, alpha.to(dtype=output.dtype)), dim=-1)
    return output


def frame_generation(
    images: Any,
    generation: Record,
    mode: str,
    automatic_shot_change_detection: bool,
    shot_change: bool,
    image_encoding: str,
) -> Any:
    images = images[..., :3]
    if images.shape[0] < 2:
        return images
    torch, nvvfx, device, device_index = _runtime()
    if generation.key == "frame rate multiplier":
        multiplier = cast(int, generation["multiplier"])
        generated_per_pair = multiplier - 1
    elif generation.key == "specific timestep":
        multiplier, generated_per_pair = 2, 1
    else:
        raise ValueError(f"Unsupported frame generation: {generation.key}")
    output_count = (images.shape[0] - 1) * (generated_per_pair + 1) + 1
    output = torch.empty(
        (output_count, *images.shape[1:]), device=images.device, dtype=images.dtype
    )
    output[0].copy_(images[0])
    _, height, width, _ = images.shape
    packed = image_encoding == "10-bit RGB (RGB10A2)"
    with (
        _effect_errors(nvvfx),
        torch.cuda.device(device),
        nvvfx.VideoFrameGeneration(
            mode=nvvfx.VideoFrameGeneration.Mode[mode],
            automatic_shot_change_detection_enabled=automatic_shot_change_detection,
            device=device_index,
            image_encoding=nvvfx.ImageEncoding.RGB10A2 if packed else nvvfx.ImageEncoding.RGB8,
        ) as effect,
    ):
        effect.input_width, effect.input_height = width, height
        effect.frame_multiplier = multiplier
        effect.load()
        output_index = 1
        previous_frame = _prepare(torch, images[0], device, packed)
        for current_image in images[1:]:
            current_frame = _prepare(torch, current_image, device, packed)
            if generation.key == "frame rate multiplier":
                for frame_index in range(1, multiplier):
                    result = effect.run(
                        previous_frame,
                        current_frame,
                        frame_index=frame_index,
                        shot_change=shot_change,
                    )
                    _copy_output(torch, result.image, output[output_index], packed)
                    output_index += 1
            else:
                result = effect.run_at_timestep(
                    previous_frame,
                    current_frame,
                    generation["timestep"],
                    shot_change=shot_change,
                )
                _copy_output(torch, result.image, output[output_index], packed)
                output_index += 1
            output[output_index].copy_(current_image)
            output_index += 1
            previous_frame = current_frame
    return output
