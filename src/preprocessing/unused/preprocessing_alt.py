import os.path as path
import numpy as np
import argparse
from sklearn.preprocessing import minmax_scale
from scipy import ndimage

# import xlsxwriter as xls
import openpyxl as opx
import os.path as path


def signal_selection(no_sig, sel=0):
    if no_sig == 1:
        channels = [sel]
    elif no_sig == 2:
        channels = [2, 3]
    elif no_sig == 3:
        channels = [0, 1, 3]
    else:
        channels = [i for i in range(no_sig)]

    return channels


def check_processed_data(x, y):

    import random

    print("=> checking processed data.")
    L = 1

    length_x = x.shape[0]
    length_y = len(y)

    # check for same length
    assert length_x == length_y
    print(f"==> len(x): {length_x} == len(y): {length_y}")

    beats, non_beats = 0, 0
    for _y in y:
        if _y == 1:
            beats += 1
        else:
            non_beats += 1

    assert len(x[random.randint(0, length_x - 1), :]) == 501
    print("==> segment length checked.")

    return beats, non_beats


def init_excel_file(_path, _sheet):

    # init excel file and insert first entry
    if not path.isfile(_path):
        workbook = opx.Workbook(_path)
        if _sheet not in workbook.sheetnames:
            workbook.create_sheet(_sheet)

        workbook.save(_path)
        workbook.close()

        return True
    else:
        return False


def write_headers(_path, _sheet, _headers):

    workbook = opx.load_workbook(_path)
    worksheet = workbook[_sheet]

    if _sheet not in workbook.sheetnames:
        workbook.create_sheet(_sheet)

    # write headers
    current_row = len(worksheet['A']) + 1
    for i in range(len(_headers)):
        current_cell = worksheet.cell(row=current_row, column=i + 1)
        current_cell.value = _headers[i]

    workbook.save(_path)
    workbook.close()


def append_to_excel(_path, _sheet, _data):

    # appending to existing excel file
    workbook = opx.load_workbook(_path)
    worksheet = workbook[_sheet]

    if _sheet not in workbook.sheetnames:
        workbook.create_sheet(_sheet)

    # append any entry
    current_row = len(worksheet['A']) + 1
    for i in range(len(_data)):
        current_cell = worksheet.cell(row=current_row, column=i + 1)
        current_cell.value = _data[i]

    workbook.save(_path)
    workbook.close()


def export_to_excel(data, r_type, voter=False):

    parent_dir = path.abspath(path.join("../.."))
    if voter:
        excel_path = f'{parent_dir}/out/test/{r_type}/results_voter.xlsx'
    else:
        excel_path = f'{parent_dir}/out/test/{r_type}/results.xlsx'

    sheet_name = f'{r_type}'

    headers = ["Post", "DS", "K", "TP", "FP", "TN", "FN", "PPV", "SSV", "Score"]

    init = init_excel_file(excel_path, sheet_name)
    if init:
        assert len(headers) == len(data)
        write_headers(excel_path, sheet_name, headers)
    append_to_excel(excel_path, sheet_name, data)


def group_by_increasing_index(array):
    result = [[array[0]]]

    for i in range(1, len(array)):
        if array[i-1] + 1 == array[i]:
            result[-1].append(array[i])
        else:
            result.append([array[i]])

    return result


def fft(sig_data):

    import numpy as np
    from scipy import fftpack

    fs = 500  # sampling frequency
    l = sig_data.shape[1]
    data = sig_data[0, :]

    # with numpy
    fourier_transform = np.fft.fft(data) / l
    fourier_transform = fourier_transform[range(int(l/2))]
    fourier_transform = abs(fourier_transform)

    tp_count = l
    values = np.arange(int(tp_count/2))
    time_period = tp_count / fs
    frequencies = values / time_period

    """
    # with scipy
    x = fftpack.fft(sig_data)
    freqs = fftpack.fftfreq(len(x)) * fs
    """

    return fourier_transform, frequencies


def evaluate_performance(predict_val, true_val, eval_val=None):

    from sklearn.metrics import confusion_matrix

    if eval_val is None:
        eval_val = [0, 0]

    # path_out_dir = f'./Saves/Logs/Test/{db}'
    # utils.create_dir(path_out_dir)

    assert(len(predict_val) == len(true_val))

    tn, fp, fn, tp = confusion_matrix(true_val, predict_val).ravel()

    # calculate gross and average sensitivity
    ssv = round((tp / (tp + fn)) * 100, 2)
    # sens_avg = round(sens_gross / len(predict_val), 2)

    # calculate gross and average positive predicted value
    ppv = round((tp / (tp + fp)) * 100, 2)
    # ppv_avg = round(ppv_gross / len(predict_val), 2)

    # calculate overall performance score
    score = round((ssv + ppv) / 2, 2)

    data = [tp, fp, tn, fn, ppv, ssv, score]

    print("\n#----- PERFORMANCE SCORES -----#")
    print(f"Accuracy: {round(eval_val[1], 2)} - Loss: {round(eval_val[0], 5)}")
    print(f"TP: {tp} - FP: {fp} - TN: {tn} - FN: {fn}")
    print(f"Sensitivity: {ssv}")
    print(f"PPV: {ppv}")
    print(f"Overall score: {score}")
    print("#------------------------------#")

    return data

# set numpy seed for reproduction
seed = 3010
np.random.seed(seed)

PARENT_DIR = path.abspath(path.join("../.."))
FRAME_RATE = 500
M = 501  # size of snippet windows
U = [10, 2]  # overlap of snippets in samples ==> index{0} = train, index{1} = test
NO_SIGNALS = 2  # choose the number of signals extracted from the merged data set; relates to the "_pick" parameter

# optional parameter to pick a specific signal 0-3 in order to train and test the corresponding cnn model
# in the context of the voting approach; default value = 0 ==> first signal (ecg)
# signals are stored in the "merged" directory in one data set with K channels, where K indicates the number of signals
# 0=ecg, 1=bcg, 2=ppg, 3=ippg
_pick = 2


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


def signal_improvement(inc_signal):

    win_size = int(0.2 * FRAME_RATE)
    med_flt_sig = ndimage.median_filter(inc_signal, win_size)

    win_size = int(0.6 * FRAME_RATE)
    med_flt_sig = ndimage.median_filter(med_flt_sig, win_size)

    # subtract filtered signal from original signal
    flt_sig = inc_signal - med_flt_sig

    # normalize signal snippet
    norm_sig = minmax_scale(flt_sig, feature_range=(-1, 1))

    return norm_sig


def process_data(data, ant_data, u, trained_data=None, test=False):
    import re
    import wfdb

    # declare numpy array holding all necessary data to be fed into the CNN
    x_all = np.zeros(shape=(1, M, NO_SIGNALS), dtype=np.float64)
    y_all = np.zeros(shape=(1, 1), dtype=np.float64)

    # remove first zeroed entries in newly declared arrays
    x_all = x_all[1:, :]
    y_all = y_all[1:, :]

    for i in range(len(data)):

        # count beats
        beats = 0

        # select correct file and corresponding annotations
        data_file = data[i]
        data_name = ''.join(re.findall('(\d{4})_', data_file))

        ant_file = ant_data[i]
        ant_name = ''.join(re.findall('(\d{4})_', ant_file))
        # if ant_file == ant_name:
        print(f"\nACTUAL DATA: {data_name}\nACTUAL ANNOTATIONS: {ant_name}")

        # load data for further processing
        signal_data = np.load(data_file)
        annotations = np.load(ant_file)

        # determine which signals are chosen depending on NO SIGNALS
        channels = signal_selection(NO_SIGNALS, _pick)

        channels = tuple(channels)
        print(f"=> channels {list(channels)} selected.")
        signal_data = signal_data[:, channels]
        print("=> data loaded.")

        # skip zero signals
        sum_signal = int(np.sum(signal_data))
        if sum_signal == 0:
            print(f"=> no signal data available (skipping {data_name}).")
            continue

        # improve signal
        for channel in range(0, NO_SIGNALS):
            signal_data[:, channel] = signal_improvement(signal_data[:, channel])

        # derive location pulses from annotations
        location_pulses = define_location_pulses(annotations)
        print("=> location pulses defined.")

        indexes_train_segments = []
        """
        # declare x and y holding segments and labels
        if test:

            # subtract number of segments used for training
            num_rows = int((len(signal_data) - M) / u)

            if data_name in trained_data:
                print(f"=> data also used for train: {data_name}")
                indexes_train_segments = list(range(num_rows))[0::U[0]]
                # print(f"=> number of train segments: {num_rows_train}")
                print(f"=> number of test segments: {num_rows}")
                print(f"=> len index train segments: {len(indexes_train_segments)}")
                # print(f"=> number of test segments: {num_rows_test}")
                break
        else:
            num_rows = int((len(signal_data) - M) / u)
            print(f"=> number of train segments: {num_rows}")
        """
        num_rows = int((len(signal_data) - M) / u)
        x = np.zeros(shape=(num_rows, M, NO_SIGNALS), dtype=np.float64)
        y = np.zeros(shape=(num_rows, 1), dtype=np.float64)

        # initiate borders of signal window
        left = 0
        ovl_left = 0  # overlay of left border in order determine segments used for training
        right = M

        print("=> generating snippets.")
        # create segments of length M and overlap O from each signal
        for ct in range(num_rows):

            # print(f"left: {left}, right: {right}")
            # define different dimensions if current snippet
            current_segment = signal_data[left:right]
            current_segment_in_samples = list(range(left, right))
            # wfdb.plot_items(current_segment)

            assert len(current_segment) == len(current_segment_in_samples)

            if len(current_segment) == M:

                # assign the current segment to array holding all segments of the actual data file
                x[ct, :] = current_segment

                # check whether the middle sample of the current segment falls within a defined location pulse
                current_segment_mid_sample = current_segment_in_samples[int(len(current_segment_in_samples) / 2)]
                is_beat = any(current_segment_mid_sample in location_pulse for location_pulse in location_pulses)

                if is_beat:
                    y[ct, :] = 1
                    beats += 1
                else:
                    y[ct, :] = 0

                # reset borders for snippet window
                left += u
                right = left + M

        print(f"=> total segments before applying class balance: {x.shape[0]}\n"
              f"=> total number of counted beats: {beats}")

        """
        if test:
            print(f"==> remove known training segments from test data.")
            x_revised = np.delete(x, indexes_train_segments, axis=0)
            y_revised = np.delete(y, indexes_train_segments, axis=0)
            x = np.copy(x_revised)
            y = np.copy(y_revised)
            print(f"=> new total number of test segments: {x.shape[0]}")
        """

        # remove overhang of zero labels to balance the training set
        print("=> maintaining class balance.")
        new_x, new_y = maintain_class_balance(x, y)

        # check processed data and recount total number of beats
        beats, non_beats = check_processed_data(new_x, new_y)
        print(f"=> new total number of beats: {beats}\n=> new total number of non beats: {non_beats}")

        # append balanced x, y to array containing all x, y
        print(f"=> add #{len(new_x)} snippets to container.")
        x_all = np.append(x_all, new_x, axis=0)
        y_all = np.append(y_all, new_y, axis=0)

        # print(f"=> counted #{beats} beats.\n=> total number of segments: {x_all.shape[0]}")

    return x_all, y_all, beats


def start(signal_data, annotation_data, rtype, train=False, test=False):

    import re
    from random import randint

    # sort data
    signal_data = sorted(signal_data)
    annotation_data = sorted(annotation_data)

    # check if there are annotations for each file
    assert len(signal_data) == len(annotation_data)
    """
    # check if data is sorted correctly
    rnd_no = randint(0, len(signal_data) - 1)
    rnd_data_file = signal_data[rnd_no]
    rnd_ant_file = annotation_data[rnd_no]
    data_file_name = re.findall(r'[+-]?\d+', rnd_data_file)[0]
    annotation_file_name = re.findall(r'[+-]?\d+', rnd_ant_file)[0]
    assert data_file_name == annotation_file_name
    """
    # get random training sets
    test_data = np.array(signal_data)
    test_annotation = np.array(annotation_data)
    # random_indexes = list(np.random.permutation(np.arange(0, len(signal_data)))[:int(len(signal_data)/2)])
    # training_set = test_data[random_indexes]
    # training_annotation_set = test_annotation[random_indexes]
    training_data = np.array(signal_data)
    training_annotation = np.array(annotation_data)

    train_data_names = [re.findall(r'[+-]?\d+', fn)[1] for fn in training_data]

    # ----- GENERAl INFO -----
    print("\n#----- GENERAL META DATA -----#")
    print(f"TRAIN FILES: {train_data_names}\nRECORD TYPE: {rtype}\nNO SIGNALS: {NO_SIGNALS}"
          f"\nSEGMENT LENGTH: {M}\nOVERLAP TRAIN: {U[0]}\nOVERLAP TEST: {U[1]}")

    # ----- GENERATE TRAINING SNIPPETS -----
    if train:
        print("\n#----- GENERATING TRAIN DATA -----#")

        for i in range(len(training_data)):
            print(f"##### {i + 1} TRANING SET #####\n")
            print(f"remove data set at index {i} from training data.")
            training_set = np.delete(training_data, i)
            training_annotation_set = np.delete(training_annotation, i)

            # use every second data set for training => 6 out of 12
            x, y, _ = process_data(training_set, training_annotation_set, U[0])

            assert x.shape[0] == y.shape[0]

            # count all generated training segments
            train_count = len(x)

            # save train data and meta to disk
            print("==> saving training set to disk.")
            np.save(f'{PARENT_DIR}/data/preprocessed/train/{rtype}/train_x_without_{i}.npy', x)
            np.save(f'{PARENT_DIR}/data/preprocessed/train/{rtype}/train_y_without_{i}.npy', y)
            log_file = f'{PARENT_DIR}/data/preprocessed/train/{rtype}/train_meta_without_{i}.txt'
            with open(log_file, "w") as log:
                log.write(f"TRAIN DATA\ntotal number of snippets = {train_count}")
            print("#------------------------------------#")

    # ----- GENERATE TEST SNIPPETS -----
    if test:
        print("\n#----- GENERATING TEST DATA -----#")
        for i in range(test_data.shape[0]):

            x, y, hb = process_data([test_data[i]], [annotation_data[i]], U[1], train_data_names, True)

            assert x.shape[0] == y.shape[0]

            # count all generated test segments
            test_count = len(x)

            file_name = re.findall(r'[+-]?\d+', test_data[i])[1]

            if x.shape[0] != 0:
                # save train data and meta to disk
                print("==> saving test set to disk.")
                np.save(f'{PARENT_DIR}/data/preprocessed/test/{rtype}/test_{file_name}_x_{i}.npy', x)
                np.save(f'{PARENT_DIR}/data/preprocessed/test/{rtype}/test_{file_name}_y_{i}.npy', y)
                log_file = f'{PARENT_DIR}/data/preprocessed/test/{rtype}/test_{file_name}_meta_{i}.txt'
                with open(log_file, "w") as log:
                    log.write(f"TEST DATA\ntotal number of snippets: {test_count}\ntotal number of heart beats: {hb}")
                print("#------------------------------------#")

    print("> DONE.")


def run(r_type, train, test):

    import glob

    print("> INIT.")
    local_data_dir = f"{PARENT_DIR}/data/merged/{r_type}/"
    local_ant_dir = f"{PARENT_DIR}/data/annotations/{r_type}/"
    ext = '*.npy'
    print(local_data_dir)

    all_data_files = glob.glob(local_data_dir + ext)
    all_ant_files = glob.glob(local_ant_dir + ext)
    print("> FILES COLLECTED.")
    print(all_data_files)
    # start the preprocessing
    start(all_data_files, all_ant_files, r_type, train, test)


def argument_parser():
    parser = argparse.ArgumentParser(description='This script is for generating test and train data.')
    parser.add_argument('record_type', type=str, help='Choose "motion" or "rest"')

    parser.add_argument('--train', type=int)
    parser.add_argument('--test', type=int)

    params = parser.parse_args(['motion', '--train', '1', '--test', '0'])

    return params


if __name__ == "__main__":
    p = argument_parser()
    run(p.record_type, p.train, p.test)
