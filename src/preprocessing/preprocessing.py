import numpy as np
import argparse
from scipy import signal
import re
import matplotlib.pyplot as plt
import random
import shutil
import os

from config_preprocessing import *


def signal_selection(no_sig, sel=0):
    channels = [2, PICK]

    return tuple(channels)


def check_processed_data(x, y):

    print("PREP:CHECK_PRECESSED_DATA: => checking processed data.")

    length_x = x.shape[0]
    length_y = len(y)

    # check for same length
    assert length_x == length_y
    print(f"PREP:CHECK_PRECESSED_DATA: ==> len(x): {length_x} == len(y): {length_y}")

    beats, non_beats = 0, 0
    for _y in y:
        if _y == 1:
            beats += 1
        else:
            non_beats += 1

    assert len(x[random.randint(0, length_x - 1), :]) == 501
    print("PREP:CHECK_PRECESSED_DATA: ==> segment length checked.")

    return beats, non_beats


def maintain_class_balance(segment_set, label_set):

    all_zero_index = np.where(label_set == 0)[0].tolist()
    all_one_index = np.where(label_set == 1)[0].tolist()
    if len(all_zero_index) >= len(all_one_index):
        del_no = len(all_zero_index) - len(all_one_index)
        np.random.shuffle(all_zero_index)
        to_delete = all_zero_index[:del_no]
        print(f"==> removing #{del_no} zero-labeled snippets.")
    elif len(all_one_index) >= len(all_zero_index):
        del_no = len(all_one_index) - len(all_zero_index)
        np.random.shuffle(all_one_index)
        to_delete = all_one_index[:del_no]
        print(f"==> removing #{del_no} one-labeled snippets.")
    else:
        to_delete = []

    # delete corresponding rows in both data sets
    segment_set = np.delete(segment_set, to_delete, axis=0)
    label_set = np.delete(label_set, to_delete, axis=0)

    return segment_set, label_set


def define_location_pulses(actual_annotations):

    all_location_pulses = []

    for annotation in actual_annotations:
        left = annotation - 37
        right = annotation + 38

        if left >= 0:
            single_location_pulse = list(range(left, right))
            all_location_pulses.append(single_location_pulse)

    return all_location_pulses


def signal_filter(signal_data):
    if signal_data.dtype != "float64":
        signal_data = signal_data.astype(np.float64)

    # filter ECG
    sos = signal.butter(2, [1, 15], 'band', output='sos', fs=500)
    signal_data[:, 0] = signal.sosfilt(sos, signal_data[:, 0])

    # filter PPG
    sos = signal.butter(2, [0.6, 2], 'band', output='sos', fs=500)
    signal_data[:, 1] = signal.sosfilt(sos, signal_data[:, 1])

    return signal_data


def signal_normalize(signal_data):
    if signal_data.dtype != "float64":
        signal_data = signal_data.astype(np.float64)

    for i in range(len(signal_data)):
        for j in range(len(signal_data[i])):
            signal_data[i][j] = signal_data[i][j] / (2 ** 16) - 0.5

    return signal_data


def signal_plot(signal_data):
    x = np.arange(0, len(signal_data[0]), 1)
    fig, axs = plt.subplots(len(signal_data))
    for i in range(len(signal_data)):
        axs[i].plot(x, signal_data[i], label=str(i))
        axs[i].legend()
        axs[i].grid()

    plt.show()


def signal_slicer(signal_data, location_pulses, overlap):

    beats = 0

    num_windows = int((len(signal_data) - WINDOW_SIZE) / overlap)
    print('PREP:SIGNAL_SLICER: num_rows = ' + str(len(signal_data)))
    x = np.zeros(shape=(num_windows, WINDOW_SIZE, NUM_SIGNALS), dtype=np.float64)
    y = np.zeros(shape=(num_windows, 1), dtype=np.float64)

    print("PREP:SIGNAL_SLICER: => generating snippets.")

    # initiate borders of signal window
    left = 0
    right = WINDOW_SIZE

    # create segments of length WINDOW_SIZE and overlap O from each signal
    for window_index in range(num_windows):

        # define different dimensions if current snippet
        current_segment = signal_data[left:right]
        current_segment_in_samples = list(range(left, right))

        assert len(current_segment) == len(current_segment_in_samples)

        if len(current_segment) == WINDOW_SIZE:

            # assign the current segment to array holding all segments of the actual data file
            x[window_index, :] = current_segment

            # check whether the middle sample of the current segment falls within a defined location pulse
            current_segment_mid_sample = current_segment_in_samples[int(len(current_segment_in_samples) / 2)]
            is_beat = any(current_segment_mid_sample in location_pulse for location_pulse in location_pulses)

            if is_beat:
                y[window_index, :] = 1
                beats += 1
            else:
                y[window_index, :] = 0

            # reset borders for snippet window
            left += overlap
            right = left + WINDOW_SIZE

    print(f"PREP:SIGNAL_SLICER: => total segments before applying class balance: {x.shape[0]}\n"
          f"PREP:SIGNAL_SLICER: => total number of counted beats: {beats}")

    return x, y


def build_np_array(x, y):
    # declare numpy array holding all necessary data to be fed into the CNN
    np_x = np.zeros(shape=(1, WINDOW_SIZE, NUM_SIGNALS), dtype=np.float64)
    np_y = np.zeros(shape=(1, 1), dtype=np.float64)

    # remove first zeroed entries in newly declared arrays
    np_x = np_x[1:, :]
    np_y = np_y[1:, :]

    # append x, y to array containing all x, y
    for i in range(len(x)):
        np_x = np.append(np_x, x[i], axis=0)
        np_y = np.append(np_y, y[i], axis=0)

    return np_x, np_y


def process_data(data, annotation_data, overlap):

    # declare array holding all necessary data to be fed into the CNN later converted to np.array
    x_all = []
    y_all = []

    for i in range(len(data)):

        # select correct file and corresponding annotations
        data_file = data[i]
        data_name = ''.join(re.findall('(\d{4})_', data_file))

        ant_file = annotation_data[i]
        ant_name = ''.join(re.findall('(\d{4})_', ant_file))
        print(f"\nPREP:PROCESS_DATA: ACTUAL DATA: {data_name}\nACTUAL ANNOTATIONS: {ant_name}")

        # load data for further processing
        signal_data = np.load(data_file)
        annotations = np.load(ant_file)

        # determine which signals are chosen depending on NUM SIGNALS
        channels = signal_selection(NUM_SIGNALS, PICK)
        print(f"PREP:PROCESS_DATA: => channels {list(channels)} selected.")

        signal_data = signal_data[:, channels]
        print("PREP:PROCESS_DATA: => data loaded.")

        if USE_FILTER:
            signal_data = signal_normalize(signal_data)
            signal_data = signal_filter(signal_data)

        # derive location pulses from annotations
        location_pulses = define_location_pulses(annotations)
        print("PREP:PROCESS_DATA: => location pulses defined.")

        x, y = signal_slicer(signal_data, location_pulses, overlap)

        # remove overhang of zero labels to balance the training set
        print("PREP:PROCESS_DATA: => maintaining class balance.")
        new_x, new_y = maintain_class_balance(x, y)

        # check processed data and recount total number of beats
        beats, non_beats = check_processed_data(new_x, new_y)
        print(f"PREP:PROCESS_DATA: => new total number of beats: {beats}\nPREP:PROCESS_DATA: => new total number of non beats: {non_beats}")

        # append balanced x, y to array containing all x, y
        print(f"PREP:PROCESS_DATA: => add #{len(new_x)} snippets to container.")

        x_all.append(new_x)
        y_all.append(new_y)

    return x_all, y_all, beats


def start(signal_data, annotation_data):

    # sort data
    signal_data = sorted(signal_data)
    annotation_data = sorted(annotation_data)

    # check if there are annotations for each file
    assert len(signal_data) == len(annotation_data)

    # make np.array for performance and storage space
    signal_data = np.array(signal_data)
    annotation_data = np.array(annotation_data)

    train_data_names = [re.findall(r'[+-]?\d+', fn)[0] for fn in signal_data]

    # ----- GENERAl INFO -----
    print("\nPREP:START: #----- GENERAL META DATA -----#")
    print(f"PREP:START: TRAIN FILES: {train_data_names}\nNUM SIGNALS: {NUM_SIGNALS}"
          f"\nWINDOW_SIZE: {WINDOW_SIZE}\nOVERLAP TRAIN: {OVERLAP[0]}\nOVERLAP TEST: {OVERLAP[1]}")

    # ----- GENERATE TRAINING SNIPPETS -----
    if IS_TRAIN:
        print("\nPREP:START: #----- GENERATING TRAIN DATA -----#")

        # use every second data set for training => 6 out of 12
        x_all, y_all, _ = process_data(signal_data, annotation_data, OVERLAP[0])

        assert len(x_all) == len(y_all)

        print(f"PREP:START: length x_all = {len(x_all)}")

        for train_set_index in range(signal_data.shape[0]):
            x = x_all[:]
            y = y_all[:]

            print(f"PREP:START: ##### {train_set_index + 1} TRANING SET #####\n")
            print(f"PREP:START: remove data set at index {train_set_index} from training data.")
            x.pop(train_set_index)
            y.pop(train_set_index)

            x, y = build_np_array(x, y)

            # count all generated training segments
            train_count = len(x)

            # save train data and meta to disk
            print("PREP:START: ==> saving training set to disk.")
            if not os.path.exists(f"{LOCAL_SAVE_DIR}train/"):
                os.makedirs(f"{LOCAL_SAVE_DIR}train/")
            np.save(f'{LOCAL_SAVE_DIR}train/train_x_without_{train_set_index}.npy', x)
            np.save(f'{LOCAL_SAVE_DIR}train/train_y_without_{train_set_index}.npy', y)
            log_file = f'{LOCAL_SAVE_DIR}train/train_meta_without_{train_set_index}.txt'
            with open(log_file, "w") as log:
                log.write(f"TRAIN DATA\ntotal number of snippets = {train_count}")
            print("PREP:START: #------------------------------------#")

    # ----- GENERATE TEST SNIPPETS -----
    if IS_TEST:
        print("\nPREP:START: #----- GENERATING TEST DATA -----#")

        x_all, y_all, hb = process_data(signal_data, annotation_data, OVERLAP[1])

        for test_set_index in range(signal_data.shape[0]):

            print(f"PREP:START: ##### {test_set_index + 1} TRANING SET #####\n")
            print(f"PREP:START: remove data set at index {test_set_index} from training data.")
            x = x_all[test_set_index]
            y = y_all[test_set_index]

            x, y = build_np_array([x], [y])

            # count all generated test segments
            test_count = len(x)

            file_name = re.findall(r'[+-]?\d+', signal_data[test_set_index])[1]

            if x.shape[0] != 0:
                # save train data and meta to disk
                print("PREP:START: ==> saving test set to disk.")
                if not os.path.exists(f"{LOCAL_SAVE_DIR}test/"):
                    os.makedirs(f"{LOCAL_SAVE_DIR}test/")
                np.save(f'{LOCAL_SAVE_DIR}test/test_{file_name}_x_{test_set_index}.npy', x)
                np.save(f'{LOCAL_SAVE_DIR}test/test_{file_name}_y_{test_set_index}.npy', y)
                log_file = f'{LOCAL_SAVE_DIR}test/test_{file_name}_meta_{test_set_index}.txt'
                with open(log_file, "w") as log:
                    log.write(f"TEST DATA\ntotal number of snippets: {test_count}\ntotal number of heart beats: {hb}")
                print("PREP:START: #------------------------------------#")

    print("PREP:START: > DONE.")


def run():

    import glob

    # set numpy seed for reproduction
    np.random.seed(SEED)

    print("PREP:RUN: > INIT.")
    ext = '*.npy'
    print(f"PREP:RUN: LOCAL_DATA_DIR={LOCAL_DATA_DIR}")

    all_data_files = glob.glob(LOCAL_DATA_DIR + ext)
    all_ant_files = glob.glob(LOCAL_ANT_DIR + ext)

    # filter bei name
    if INCLUDED_DATA_STRING:
        all_data_files = [file for file in all_data_files if INCLUDED_DATA_STRING in file]
        all_ant_files = [file for file in all_ant_files if INCLUDED_DATA_STRING in file]

    print("PREP:RUN: > FILES COLLECTED.")
    print(f"PREP:RUN: all_data_files={all_data_files}")
    print(f"PREP:RUN: len(all_data_files)={len(all_data_files)}")

    print("PREP:RUN: saving prep_config")
    if not os.path.exists(LOCAL_SAVE_DIR):
        os.makedirs(LOCAL_SAVE_DIR)
    shutil.copy("config_preprocessing.py", f"{LOCAL_SAVE_DIR}prep_config_save.py")

    # start the preprocessing
    start(all_data_files, all_ant_files)


if __name__ == "__main__":
    run()
