import os.path as path
import numpy as np
import random as rnd
import wfdb

PARENT_DIR = path.abspath(path.join("../.."))
RECORD_TYPE = "rest"
DATA_SET = "train"
L = 1


_path_to_x = f"{PARENT_DIR}/data/preprocessed/{DATA_SET}/{RECORD_TYPE}/{DATA_SET}_x.npy"
_path_to_y = f"{PARENT_DIR}/data/preprocessed/{DATA_SET}/{RECORD_TYPE}/{DATA_SET}_y.npy"

x = np.load(_path_to_x)
y = np.load(_path_to_y)

length_x = x.shape[0]
length_y = len(y)

# check for same length
assert length_x == length_y
print(f"len(x): {length_x} == len(y): {length_y}")

# check if labeling is correct (randomized) ==> looking for Label L with either L=1 or L=0
not_found = True

while not_found:
    _any = rnd.randint(0, length_x-1)
    not_found = False if y[_any] == L else True

print(f"random x,y: {_any}")

_x = x[_any, :]

assert len(_x[:, 0]) == 251

wfdb.plot_items(_x)




