import os
import numpy


def get_current_files(files, file_abbr, sig_type="ref"):
    current_files = [f for f in files if file_abbr in f]

    if len(current_files) >= 2 and sig_type == "ref":
        current_file = current_files[1]
    else:
        current_file = current_files[0]

    return current_file


def save_signal_data(rec_type, f_abbr, sig_type, ref_sig):

    parent_dir = os.path.abspath('../..')
    path_to = f'{parent_dir}/data/raw/{sig_type.upper()}/'
    file_name = f'{f_abbr}_{sig_type}_{rec_type}.npy'

    numpy.save(path_to + file_name, ref_sig)
    print("> SAVING.")
