"""Count the labels and measure the accuracy of always predicting above."""
import json
import sys
from pathlib import Path


def inspect_split(path):
    with open(path, encoding="utf-8") as file:
        samples = json.load(file)

    below_count = 0
    above_count = 0
    for point, label in samples:
        if label == 0:
            below_count += 1
        elif label == 1:
            above_count += 1
        else:
            raise ValueError(f"Unexpected label in {path.name}: {label}")

    if not samples:
        raise ValueError(f"No samples in {path.name}")

    accuracy = above_count / len(samples)
    print(f"{path.name}: below = {below_count}, above = {above_count}, "
          f"always-above accuracy = {accuracy:.2%}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass one or more JSON filenames after inspect_labels.py")
    for filename in sys.argv[1:]:
        inspect_split(Path(filename))
