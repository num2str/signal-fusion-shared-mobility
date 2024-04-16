import os
import os.path as path
import utils
from wfdb import processing
import numpy
import wfdb

file_name = "Murata_14b"
ext = ".txt"
mode = "Bewegung"
working_dir = f"Aufnahme_14_5835/{mode}/"


def resampling(signal_data, rate):

    resampled_data = processing.resample_sig(x=signal_data, fs=rate, fs_target=250)

    return resampled_data[0]


def hex_converter(file):
    conversion = []

    with open(file) as fp:
        row = fp.readline()
        while row:
            row = fp.readline()
            if row != "":
                dec_value = int(row, 16)
                conversion.append(dec_value)

    bcg_data = numpy.array(conversion)
    print(f"ORIGIN SIGNAL LENGTH: {len(bcg_data)}")

    bcg_data = resampling(bcg_data, 1000)
    print(f"NEW SIGNAL LENGTH: {len(bcg_data)}")

    return bcg_data


def extract_bcg_data(file):
    bcg_data = []
    with open(file, "r") as f:
        row = f.readline()
        while row:
            row = f.readline()
            if row != "":
                data_list = row.split(',')
                bcg_value = int(data_list[-3])
                if bcg_value != 0:
                    bcg_value = bcg_value * 10 ** (-3)

            bcg_data.append(bcg_value)
    print(f"ORIGIN SIGNAL LENGTH: {len(bcg_data)}")
    bcg_data = numpy.array(bcg_data)

    bcg_data = resampling(bcg_data, 1)

    return bcg_data


def run():

    up_dir = path.abspath(path.join("../../.."))
    file = up_dir + '/Laboraufnahmen/' + working_dir + file_name + ext

    # data = extract_bcg_data(file)
    data = hex_converter(file)

    parent_dir = os.path.abspath('../..')
    numpy.save(f"{parent_dir}/data/MURATA/{file_name}.npy", data)
    wfdb.plot_items(numpy.load(f"{parent_dir}/data/MURATA/{file_name}.npy"))


if __name__ == "__main__":
    run()
