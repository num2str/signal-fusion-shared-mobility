import csv
import os
import os.path as path
import numpy
import utils
from wfdb import processing
import wfdb


target_sampling_rate = 250


def get_csv_files(path):
    motion, rest = [], []

    for root, directories, files in path:
        for file in files:

            path_to_file = os.path.join(root, file)
            if '.csv' in file:  # filter for .csv format files
                if 'Bewegung' in path_to_file:
                    motion.append(path_to_file)
                else:
                    rest.append(path_to_file)

    return motion, rest


def resampling(signal_data, rate):

    resampled_data = processing.resample_sig(x=signal_data, fs=rate, fs_target=target_sampling_rate)

    return resampled_data[0]


def get_bcg_signal(files, r_type):

    import re

    for csv_file in files:
        print(f"CURRENT FILE: {csv_file}")
        file_name = re.findall('_(\d{4})', csv_file)[0]
        bcg_values = []
        with open(csv_file) as file:
            reader = csv.reader(file, delimiter=';')
            for row in reader:
                if len(row) > 1:
                    bcg_values.extend(row)

        bcg_data = [float(i) * (10 ** (-3)) for i in bcg_values]
        print(f"ORIGIN SIGNAL LENGTH: {len(bcg_data)}")

        bcg_data = numpy.array(bcg_data)
        bcg_data = resampling(bcg_data, 200)
        print(f"RESAMPLED SIGNAL LENGTH: {len(bcg_data)}")

        # wfdb.plot_items(bcg_data)
        utils.save_signal_data(r_type, file_name, "bcgv", bcg_data)


def run():
    up_dir = path.abspath(path.join("../../.."))
    path_to = os.walk(up_dir + '/Laboraufnahmen')
    csv_motion, csv_rest = get_csv_files(path_to)
    get_bcg_signal(csv_motion, "motion")
    get_bcg_signal(csv_rest, "rest")


if __name__ == "__main__":
    run()
