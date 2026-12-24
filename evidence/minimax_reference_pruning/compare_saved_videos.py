"""Compares saved MiniMax H3 reference pruning videos pair by pair.

Reads the four files saved by the two installs on X570 and the two files the
SidePC node-path run decoded, and reports picture PSNR and luma SSIM per pair and
audio correlation at the best alignment. Every input is a lossy encode, so equal
pictures are not expected; the numbers separate "same take" from "another take".
CPU only.

Usage: python compare_saved_videos.py <x570 videos dir> <sidepc run dir> <out dir>
"""

import json
import sys
import wave
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image


def decode(path):
    frames, audio, rate = [], [], None
    with av.open(str(path)) as container:
        streams = [s for s in container.streams if s.type in ("video", "audio")]
        for frame in container.decode(*streams):
            if isinstance(frame, av.VideoFrame):
                frames.append(frame.to_ndarray(format="rgb24"))
            else:
                rate, channels = frame.sample_rate, len(frame.layout.channels)
                samples = frame.to_ndarray().astype(np.float32)
                audio.append(samples if frame.format.is_planar else samples.reshape(-1, channels).T)
    waveform = np.concatenate(audio, axis=1) if audio else None
    sidecar = path.with_suffix(".wav")
    if waveform is None and sidecar.exists():
        # The SidePC run wrote its audio beside the picture as 16-bit PCM.
        with wave.open(str(sidecar), "rb") as source:
            rate, channels = source.getframerate(), source.getnchannels()
            data = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        waveform = (data.astype(np.float32) / 32768.0).reshape(-1, channels).T
    return np.stack(frames), waveform, rate


def ssim_frames(a, b):
    # Luma SSIM per frame with an 11x11 Gaussian window (sigma 1.5); a, b are [T, H, W, 3] in 0..1.
    weights = torch.tensor([0.299, 0.587, 0.114])
    a, b = (a * weights).sum(-1)[:, None], (b * weights).sum(-1)[:, None]
    x = torch.arange(11, dtype=torch.float32) - 5
    g = torch.exp(-x * x / (2 * 1.5**2))
    g /= g.sum()

    def blur(v):
        v = torch.nn.functional.conv2d(v, g.view(1, 1, 11, 1))
        return torch.nn.functional.conv2d(v, g.view(1, 1, 1, 11))

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b, cov = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2, blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return value.mean(dim=(1, 2, 3))


def best_correlation(a, b, max_lag=4096):
    # Mono mixdowns; the encoders pad differently, so search a small lag window.
    a, b = a.mean(0), b.mean(0)
    best = (-2.0, 0)
    for lag in range(-max_lag, max_lag + 1, 16):
        x, y = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
        n = min(len(x), len(y))
        if n < 16000:
            continue
        x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
        denominator = float(np.sqrt((x * x).sum() * (y * y).sum()))
        value = float((x * y).sum() / denominator) if denominator else 0.0
        if value > best[0]:
            best = (value, lag)
    return best


def main():
    x570, sidepc, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "x570_rust_none": x570 / "h3-reference-pruning-none_00001.mp4",
        "x570_rust_0p7": x570 / "h3-reference-pruning-codecopsd-0p7_00001.mp4",
        "x570_python_none": x570 / "h3-reference-pruning-none_00002.mp4",
        "x570_python_0p7": x570 / "h3-reference-pruning-codecopsd-0p7_00002.mp4",
        "sidepc_python_none": sidepc / "dense_1.mp4",
        "sidepc_python_0p7": sidepc / "pruned_1.mp4",
    }
    videos, audios, facts = {}, {}, {}
    for name, path in files.items():
        frames, waveform, rate = decode(path)
        videos[name] = torch.from_numpy(frames).float() / 255.0
        audios[name] = waveform
        facts[name] = {
            "file": path.name,
            "frames_shape": list(frames.shape),
            "audio_shape": None if waveform is None else list(waveform.shape),
            "audio_rate": rate,
        }
    pairs = [
        ("x570_rust_none", "x570_python_none"),
        ("x570_rust_0p7", "x570_python_0p7"),
        ("x570_rust_0p7", "x570_rust_none"),
        ("x570_python_0p7", "x570_python_none"),
        ("x570_python_none", "sidepc_python_none"),
        ("x570_python_0p7", "sidepc_python_0p7"),
        ("x570_rust_none", "sidepc_python_none"),
        ("x570_rust_0p7", "sidepc_python_0p7"),
    ]
    comparisons = []
    for left, right in pairs:
        a, b = videos[left], videos[right]
        mse = ((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr = 10 * torch.log10(1 / mse)
        ssim = ssim_frames(a, b)
        record = {
            "pair": [left, right],
            "psnr_db_mean": round(float(psnr.mean()), 2),
            "psnr_db_min": round(float(psnr.min()), 2),
            "ssim_mean": round(float(ssim.mean()), 4),
            "ssim_min": round(float(ssim.min()), 4),
        }
        if audios[left] is not None and audios[right] is not None:
            value, lag = best_correlation(audios[left], audios[right])
            record["audio_correlation_best"] = round(value, 4)
            record["audio_lag_samples"] = lag
        comparisons.append(record)
        print(json.dumps(record))
    (out / "saved_video_comparison.json").write_text(
        json.dumps({"files": facts, "comparisons": comparisons}, indent=1), encoding="ascii"
    )

    # One row per file, frames 0, 18, 37, 55.
    picks = [0, 18, 37, 55]
    rows = [
        np.concatenate(
            [(videos[name][i].numpy() * 255).round().astype(np.uint8) for i in picks], axis=1
        )
        for name in files
    ]
    sheet = Image.fromarray(np.concatenate(rows, axis=0))
    sheet.resize((sheet.width // 2, sheet.height // 2)).save(out / "saved_video_contact_sheet.png")
    print("rows top to bottom:", list(files))


if __name__ == "__main__":
    main()
