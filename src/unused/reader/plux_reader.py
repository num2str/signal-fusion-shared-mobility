import os
import os.path as path
import re
import h5py
import numpy as np
import argparse
from wfdb import processing
import scipy.io as sio
import utils


"""
this script reads .h5 file format with different signal types recorded with PLUX devices. The containing signal data
is extracted and saved as easy readable numpy files (.npy) for further processing steps.

USAGE: python plux_reader.py FILE/SUBJECT SIGNAL CHANNEL
FILE/SUBJECT = "0330"
SIGNAL = ref (reference)
CHANNEL = channel_1
"""

target_frame_rate = 250


def resampling(signal_data, rate):

    resampled_data = processing.resample_sig(x=signal_data, fs=rate, fs_target=target_frame_rate)

    return resampled_data[0]


# based on my sorting the sensor raw data
def get_h5_files(path):

    h5_motion, h5_rest = [], []

    for root, directories, files in path:
        for file in files:

            path_to_file = os.path.join(root, file)

            if '.h5' in file:  # filter for .h5 format files
                if 'Bewegung' in path_to_file:
                    # print(f"PATH_TO_FILE: {path_to_file}")
                    h5_motion.append(path_to_file)
                else:
                    h5_rest.append(path_to_file)

    return h5_motion, h5_rest


def read_h5_file(current_file, channel=None):

    if channel is None:
        channel = "channel_1"

    with h5py.File(current_file, 'r') as h5_object:
        print(f"\n> CURRENT FILE: {current_file}")
        group_key = list(h5_object.keys())[0]
        h5_group = h5_object.get(group_key)

        """ meta information """
        sampling_rate = h5_group.attrs.get('sampling rate')

        print("> META INFORMATION: ")
        print(f"=> time: {h5_group.attrs.get('time')}")
        print(f"=> duration: {h5_group.attrs.get('duration')}")
        print(f"=> samples: {h5_group.attrs.get('nsamples')}")
        print(f"=> fs: {sampling_rate}")

        h5_raw_group = h5_group.get('raw')
        print(f"> CHANNELS: {str(list(h5_raw_group))}")
        print("> COLLECTING SIGNAL DATA.")
        h5_chan = h5_raw_group.get(channel)
        data_chan = [item for sublist in h5_chan for item in sublist]

        return data_chan, sampling_rate


def get_reference_signal(r_type, files, chan=None):

    for file in files:

        subject = ''.join(re.findall('_(\d{4})', file))[0:4]

        reference_data, sampling_rate = read_h5_file(file, chan)
        reference_data = np.array(reference_data)

        if sampling_rate != target_frame_rate:
            print("> RESAMPLING SIGNAL DATA.")
            reference_data = resampling(reference_data, sampling_rate)

        print(f"> SIGNAL LENGTH: {len(reference_data)}.")

        # utils.save_signal_data(r_type, ''.join(re.findall(subject, file))[0:4], "ref", reference_data)
        # sio.savemat(f"{os.path.abspath('../..')}/data/raw/{'REF'}/{subject}_{'ref'}_{r_type}.mat",
        #            dict(ecg_ref=reference_data))


def get_ecg_signal(r_type, files, chan=None):

    for file in files:
        ecg_data, sampling_rate = read_h5_file(file, chan)
        ecg_data = np.array(ecg_data)

        if sampling_rate != target_frame_rate:
            print("> RESAMPLING SIGNAL DATA.")
            ecg_data = resampling(ecg_data, sampling_rate)

        print(f"> SIGNAL LENGTH: {len(ecg_data)}.")
        utils.save_signal_data(r_type, ''.join(re.findall('_(\d{4})', file))[0:4], "ecg", ecg_data)


def get_ppg_signal(r_type, files, chan=None):

    for file in files:
        ppg_data, sampling_rate = read_h5_file(file, chan)
        ppg_data = np.array(ppg_data)

        if sampling_rate != target_frame_rate:
            print("> RESAMPLING SIGNAL DATA.")
            ppg_data = resampling(ppg_data, sampling_rate)

        print(f"> SIGNAL LENGTH: {len(ppg_data)}.")
        utils.save_signal_data(r_type, ''.join(re.findall('_(\d{4})', file))[0:4], "ppg", ppg_data)


def start_plux_reader():

    # adapt to your directory hierarchy
    up_dir = path.abspath(path.join("../../.."))  # especially these
    path_to = os.walk(up_dir + '/Laboraufnahmen')  # directory where the raw data is stored
    motion, rest = get_h5_files(path_to)

    """
    print("\nECG-DATA\n")
    get_ecg_signal("motion", motion, "channel_1")  
    get_ecg_signal("rest", rest, "channel_1")
    
    print("\nPPG-DATA\n")
    get_ppg_signal("motion", motion, "channel_10")
    get_ppg_signal("rest", rest, "channel_10")
    """

    print("\nREFERENCE-DATA\n")
    get_reference_signal("motion", motion, "channel_2")  # change channel depending on what channel the reference data is stored
    get_reference_signal("rest", rest, "channel_2")  # change channel


if __name__ == "__main__":
    start_plux_reader()