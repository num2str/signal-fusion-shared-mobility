import scipy.io as sio
import numpy as np
import os
import os.path as path
import argparse


def recalculating_annotations(ant, s):

    new_ant = [a-s for a in ant]
    new_ant = [a for a in new_ant if a >= 0]

    return new_ant


def run(sub, r_type, start):

    start = start * 1000

    parent_dir = path.abspath(path.join("../.."))

    """
    aio_file = f"{parent_dir}/data/merged/{r_type}/{sub}_{r_type}.npy"
    aio_data = np.load(aio_file, allow_pickle=True)
    print(f"Signal length: {aio_data.shape[0]}")
    """
    _path_to = f"{parent_dir}/data/annotations/{r_type}/{sub}_{r_type}_ant"
    mat_file = f"{_path_to}.mat"
    load_file = sio.loadmat(mat_file)
    keys = list(load_file.keys())
    data = load_file[keys[-1]][0]
    print(f"all origin R waves: {len(data)}")
    print(f"start sample: {start}")
    print("recalculating R wave indexes according to signal length [~]")
    data = recalculating_annotations(data, start)
    print(f"all recalculated R waves: {len(data)}")
    print("saving annotations.")
    np.save(_path_to, data)


def argument_parser():
    parser = argparse.ArgumentParser(description='This script is for recalculating R-wave positions.')
    parser.add_argument('subject', type=str, help='Choose a subject, e.g "0330"')
    parser.add_argument('record_type', type=str, help='Choose "motion" or "rest"')

    parser.add_argument('start_sample', type=int, help='Starting sample for window, e.g. 10 or 150')

    params = parser.parse_args()

    return params


if __name__ == "__main__":

    p = argument_parser()
    run(p.subject, p.record_type, p.start_sample)
