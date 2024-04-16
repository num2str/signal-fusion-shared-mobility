import os
import os.path as path
import numpy
import utils
from wfdb import processing
import wfdb


target_sampling_rate = 250


def get_camera_files(path):
    motion, rest = [], []

    for root, directories, files in path:
        for file in files:

            path_to_file = os.path.join(root, file)
            if '.txt' and 'mean_value' in file:  # second parameter depends on file naming
                if 'fahren' in path_to_file:
                    motion.append(path_to_file)
                else:
                    rest.append(path_to_file)

    return motion, rest


def resampling(signal_data, rate):

    resampled_data = processing.resample_sig(x=signal_data, fs=rate, fs_target=target_sampling_rate)

    return resampled_data[0]


def read_txt_files(files, r_type):

    import re

    for file in files:

        file_name = re.findall('_(\d{4})', file)[0]
        print(f"CURRENT FILE: {file_name}")

        green_values = []

        with open(file) as fp:
            row = fp.readline()
            while row:
                row = fp.readline()
                if row != "":
                    mean_values = re.findall(r'\(([^)]*)\)', row.strip())[0]  # searching for tuples of any size
                    regex_split = re.compile(",(?!\d)|(?<!\d),")  # splitting the content of found tuples by comma
                    green_values.append(float(regex_split.split(mean_values)[1]))  # get second value (bGra)

        green_values = numpy.array(green_values)
        print(f"ORIGIN SIGNAL LENGTH: {len(green_values)}")
        # wfdb.plot_items(green_values)

        green_values = resampling(green_values, 30)
        print(f"NEW SIGNAL LENGTH: {len(green_values)}")
        # wfdb.plot_items(green_values)

        utils.save_signal_data(r_type, file_name, "ippg", green_values)


def run():
    up_dir = path.abspath(path.join("../../.."))
    path_to = os.walk(up_dir + '/Laboraufnahmen')
    motion, rest = get_camera_files(path_to)

    read_txt_files(motion, "motion")
    read_txt_files(rest, "rest")


if __name__ == "__main__":
    run()
