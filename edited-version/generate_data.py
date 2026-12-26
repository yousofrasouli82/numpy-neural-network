import json
import random
from pathlib import Path

data_folder = Path(__file__).resolve().parent / "data"


def generate_data(count, balanced, seed):
    # A separate seed makes each split reproducible on its own.
    random.seed(seed)
    dataset = []
    below_count = 0
    above_count = 0

    while len(dataset) < count:
        x = random.uniform(-10, 20)
        y = random.uniform(-10, 20)
        z = random.uniform(-10, 20)

        result = (x - 3)**2 + (y - 5)**2 + z
        # Once a class is full, keep drawing points for the other class.
        if result < 8 and (not balanced or below_count < count // 2):
            dataset.append([[x, y, z], 0])
            below_count += 1
        elif result > 8 and (not balanced or above_count < count - count // 2):
            dataset.append([[x, y, z], 1])
            above_count += 1

    random.shuffle(dataset)
    print("below =", below_count, "above =", above_count)
    return dataset


def save_data(name, dataset):
    print("Saving", name)
    with open(data_folder / (name + ".json"), "w", encoding="utf-8") as file:
        json.dump(dataset, file)


def load_data(name):
    with open(data_folder / (name + ".json"), encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    data_folder.mkdir(exist_ok=True)
    save_data("train", generate_data(10000, True, 20))
    save_data("validation", generate_data(2000, True, 21))
    save_data("balanced_test", generate_data(2000, True, 22))
    save_data("natural_test", generate_data(10000, False, 23))
