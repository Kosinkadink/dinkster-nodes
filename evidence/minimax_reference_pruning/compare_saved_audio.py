"""Audio detail for the saved MiniMax H3 reference pruning videos. CPU only.

Prints level per file, and for every pair the peak of the normalized
cross-correlation over all lags (waveform, per channel and mono) and the
correlation of the loudness envelopes (20 ms RMS), which survives a phase or
codec difference that the waveform correlation does not.

Usage: python compare_saved_audio.py <x570 videos dir> <sidepc run dir>
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from compare_saved_videos import decode


def peak_correlation(a, b):
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    size = 1 << (2 * n - 1).bit_length()
    cross = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    index = int(np.argmax(cross))
    return float(cross[index] / denominator), index if index < size // 2 else index - size


def envelope(x, window=640):
    n = len(x) // window * window
    return np.sqrt((x[:n].reshape(-1, window) ** 2).mean(axis=1))


def main():
    x570, sidepc = Path(sys.argv[1]), Path(sys.argv[2])
    files = {
        "x570_rust_none": x570 / "h3-reference-pruning-none_00001.mp4",
        "x570_rust_0p7": x570 / "h3-reference-pruning-codecopsd-0p7_00001.mp4",
        "x570_python_none": x570 / "h3-reference-pruning-none_00002.mp4",
        "x570_python_0p7": x570 / "h3-reference-pruning-codecopsd-0p7_00002.mp4",
        "sidepc_python_none": sidepc / "dense_1.mp4",
        "sidepc_python_0p7": sidepc / "pruned_1.mp4",
    }
    audio = {name: decode(path)[1] for name, path in files.items()}
    for name, wave_ in audio.items():
        left_right = float(np.corrcoef(wave_[0], wave_[1])[0, 1]) if wave_.shape[0] > 1 else None
        print(
            json.dumps(
                {
                    "file": name,
                    "shape": list(wave_.shape),
                    "rms": round(float(np.sqrt((wave_**2).mean())), 4),
                    "peak": round(float(np.abs(wave_).max()), 4),
                    "left_right_correlation": None if left_right is None else round(left_right, 4),
                }
            )
        )
    for left, right in itertools.combinations(files, 2):
        a, b = audio[left], audio[right]
        mono = peak_correlation(a.mean(0), b.mean(0))
        channels = [peak_correlation(a[c], b[c]) for c in range(min(a.shape[0], b.shape[0]))]
        ea, eb = envelope(a.mean(0)), envelope(b.mean(0))
        n = min(len(ea), len(eb))
        print(
            json.dumps(
                {
                    "pair": [left, right],
                    "mono_peak": round(mono[0], 4),
                    "mono_lag": mono[1],
                    "channel_peaks": [round(c[0], 4) for c in channels],
                    "envelope_correlation": round(float(np.corrcoef(ea[:n], eb[:n])[0, 1]), 4),
                }
            )
        )


if __name__ == "__main__":
    main()
