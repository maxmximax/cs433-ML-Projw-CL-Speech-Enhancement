"""Difficulty levels for curriculum learning, computed from the SNR in the manifest.

Level 0 = easy   (SNR >= 7 dB)
Level 1 = medium (0 <= SNR < 7 dB)
Level 2 = hard   (SNR < 0 dB)

Run from NeMoSimplified/:
    python3 -m curriculum.difficulty ../data/pvqd_enh_chime/dataset_train.json
"""
import json
import sys
from collections import Counter

EASY, MEDIUM, HARD = 0, 1, 2
LEVEL_NAMES = {EASY: "easy", MEDIUM: "medium", HARD: "hard"}


def snr_to_level(snr: float, easy_min: float = 7.0, medium_min: float = 0.0) -> int:
    """Map an SNR in dB to a level. High SNR means quiet noise, so it is easy."""
    if snr >= easy_min:
        return EASY
    if snr >= medium_min:
        return MEDIUM
    return HARD


def load_levels(manifest_path: str, easy_min: float = 7.0, medium_min: float = 0.0) -> list[int]:
    """Return one level per manifest line, in file order.

    The order matters: dataset item i is manifest line i, and the sampler
    hands out indices, so levels[i] must describe line i.
    """
    levels = []
    with open(manifest_path) as f:
        for line in f:  # JSON Lines: one JSON object per line
            if line.strip():
                snr = float(json.loads(line)["snr"])
                levels.append(snr_to_level(snr, easy_min, medium_min))
    return levels


if __name__ == "__main__":
    levels = load_levels(sys.argv[1])
    counts = Counter(levels)
    for level, name in LEVEL_NAMES.items():
        print(f"{name:>6}: {counts[level]}")
    print(f" total: {len(levels)}")
