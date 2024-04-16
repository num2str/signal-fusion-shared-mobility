import os
import os.path as path
import utils
from wfdb import processing
import wfdb
import numpy
from sklearn.preprocessing import minmax_scale

target_frame_rate = 250

"""
DOES NOT WORK IN THIS CURRENT STATE
"""


def get_files(path):
    motion, rest = [], []

    for root, directories, files in path:
        for file in files:

            path_to_file = os.path.join(root, file)
            if 'Murata' in file:
                if 'Bewegung' in path_to_file:
                    motion.append(path_to_file)
                else:
                    rest.append(path_to_file)

    return motion, rest


def resampling(signal_data, rate):

    resampled_data = processing.resample_sig(x=signal_data, fs=rate, fs_target=target_frame_rate)

    return resampled_data[0]


def read_data(files, r_type):

    import re

    for file in files:
        print(f"CURRENT FILE: {file}")
        file_name = re.findall('_(\d{4})', file)[0]
        bcg_data = []
        with open(file, "r") as f:
            rows = f.readlines()
            print(rows)
            for nplet in rows:
                data_list = nplet.split(',')
                bcg_data.append(int(data_list[-3]) * 10**(-3))
        print(f"ORIGIN SIGNAL LENGTH: {len(bcg_data)}")
        bcg_data = numpy.array(bcg_data)

        bcg_data = resampling(bcg_data, 1)
        print(f"RESAMPLED SIGNAL LENGTH: {len(bcg_data)} samples; {len(bcg_data) // (target_frame_rate*60)}")

        utils.save_signal_data(r_type, file_name, "bcg", bcg_data)


def run():
    up_dir = path.abspath(path.join("../../.."))
    path_to = os.walk(up_dir + '/Laboraufnahmen')

    motion_files, rest_files = get_files(path_to)

    read_data(motion_files, "motion")
    read_data(rest_files, "rest")


if __name__ == "__main__":
    run()

