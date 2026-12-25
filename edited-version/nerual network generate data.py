import random
import numpy as np
import json
min = -10
max = 20
# print(random.uniform(-10, 20))
# file = open(r"C:\Users\majid\Desktop\data_for_nerual_network_train.json", 'r')
lst = []

paiin = 0
bala = 0
for i in range(12000):
    x = random.uniform(min, max)
    y = random.uniform(min, max)
    z = random.uniform(min, max)
    if ((x-3)**2) + ((y-5)**2) + (z) < 8:
        paiin += 1
        lst.append([[x,y,z],0])
    elif ((x-3)**2) + ((y-5)**2) + (z) > 8:
        bala += 1
        lst.append([[x,y,z],1])

print(f"paiin: {paiin} , bala: {bala}")
# print(bala+paiin)
# print(len(lst))
# print(lst[0])
random.shuffle(lst)
z = 0
test = lst[0:2000]
train = [i for i in lst if i not in test]

print(len(train))
print(len(test))
for i in train:
    if i[1] == 0:
        z = z + 1
print(z)
print(len(test))
file1 = open(r"D:\Bachelor Projects\05 - شبکه عصبی با NumPy\data\data_for_nerual_network_train2.json", 'w')
json.dump(train, file1)
file1.close()


file2 = open(r"D:\Bachelor Projects\05 - شبکه عصبی با NumPy\data\data_for_nerual_network_test2.json", 'w')
json.dump(test, file2)
file2.close()

