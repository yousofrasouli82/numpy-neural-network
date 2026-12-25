import json
import random
from pathlib import Path


lower_bound = -10
upper_bound = 20
dataset = []
below_count = 0
above_count = 0

for sample_index in range(12000):
    x = random.uniform(lower_bound, upper_bound)
    y = random.uniform(lower_bound, upper_bound)
    z = random.uniform(lower_bound, upper_bound)

    # Keep the original rule for points on either side of the surface.
    result = (x - 3)**2 + (y - 5)**2 + z
    if result < 8:
        below_count += 1
        dataset.append([[x, y, z], 0])
    elif result > 8:
        above_count += 1
        dataset.append([[x, y, z], 1])

print(f"Below = {below_count}, above = {above_count}")
random.shuffle(dataset)
test = dataset[0:2000]
train = [sample for sample in dataset if sample not in test]

train_below_count = 0
for point, label in train:
    if label == 0:
        train_below_count += 1

print(f"Training samples = {len(train)}, below = {train_below_count}")
print(f"Test samples = {len(test)}")

data_folder = Path(__file__).resolve().parent / "data"
data_folder.mkdir(exist_ok=True)

with open(data_folder / "train.json", "w", encoding="utf-8") as train_file:
    json.dump(train, train_file)

with open(data_folder / "test.json", "w", encoding="utf-8") as test_file:
    json.dump(test, test_file)
