import glob
import os
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping
from tensorflow.keras.models import load_model, Model
import config_heartbeat as config
from scipy.signal import find_peaks
import openpyxl as opx


def load_npy(path):
    return np.load(path)


def predict(model, x_test):
    probabilities = model.predict(x=x_test)

    return probabilities


def window_slicer(ecg_data, ppg_data):
    num_windows = int((len(ecg_data) - config.WINDOW_SIZE) / config.OVERLAP)
    #print('num_rows = ' + str(len(ecg_data)))
    x_channel1_ecg = np.zeros(shape=(num_windows, config.WINDOW_SIZE), dtype=np.float64)
    x_channel1_ppg = np.zeros(shape=(num_windows, config.WINDOW_SIZE), dtype=np.float64)
    x_channel2 = np.zeros(shape=(num_windows, config.WINDOW_SIZE, 2), dtype=np.float64)

    print("WIN_SLICER: => generating snippets.")

    # initiate borders of signal window
    left = 0
    right = config.WINDOW_SIZE

    # create segments of length WINDOW_SIZE and overlap O from each signal
    for window_index in range(num_windows):
        # define different dimensions if current snippet
        current_segment_ecg = ecg_data[left:right]
        current_segment_ppg = ppg_data[left:right]

        # assign the current segment to array holding all segments of the actual data file
        x_channel1_ecg[window_index, :] = current_segment_ecg
        x_channel1_ppg[window_index, :] = current_segment_ecg
        x_channel2[window_index, :, 0] = current_segment_ecg
        x_channel2[window_index, :, 1] = current_segment_ppg

        # reset borders for snippet window
        left += config.OVERLAP
        right = left + config.WINDOW_SIZE

    return [x_channel1_ecg, x_channel2, x_channel1_ppg]


def count_beats(predictions):
    beat = 0
    peak_pos = np.where(predictions > config.BEAT_THRESHOLD)[0]
    peak_sum = 0
    for index, peak in enumerate(peak_pos):
        if index + 1 == len(peak_pos):
            continue
        if peak + 1 == peak_pos[index + 1]:
            peak_sum += 1
        else:
            if peak_sum >= config.PEAK_NUMBER_THRESHOLD:
                beat += 1
            peak_sum = 0

    return beat


def moving_avg_filter(signal):
    window_size = config.MAF_WINDOW_SIZE

    i = 0
    moving_averages = []

    signal = np.append(np.zeros(int(window_size / 2)), [signal])
    signal = np.append(signal, np.zeros(int(window_size / 2)))

    while i < len(signal) - window_size + 1:
        window_average = round(np.sum(signal[i:i + window_size]) / window_size, 2)

        moving_averages.append(window_average)

        i += 1

    return moving_averages


def moving_conv_filter(signal):
    conv = [0.2, 0.8, 1, 0.8, 0.2]
    conv = [0.5, 1, 0.5]
    len_conv = len(conv)

    i = 0
    moving_averages = []

    signal = np.append(np.zeros(int(len_conv / 2)), [signal])
    signal = np.append(signal, np.zeros(int(len_conv / 2)))

    while i < len(signal) - len_conv + 1:
        window_average = round(np.sum(signal[i:i + len_conv] * conv) / np.sum(conv), 2)

        moving_averages.append(window_average)

        i += 1

    return moving_averages


def get_fusion_input(signal_path):
    signal_data = load_npy(signal_path)

    ref_ecg = signal_data[:, 1]
    ecg = signal_data[:, 2]
    ppg = signal_data[:, 3]

    return window_slicer(ecg, ppg)


def get_models_dict():
    model_path = "../../out/*"
    model_folder = glob.glob(model_path)

    model_dict = {}

    for folder in model_folder:
        if os.path.isdir(f"{folder}/train"):
            models = glob.glob(f"{folder}/train/*chandra*")
            model_dict[folder.split('/')[-1]] = models  # ------------- / -------------------

    return model_dict


def predictions2beats(predictions, peaks):
    beats1 = count_beats(predictions)
    #print(f"Fusion found {beats1} beats")
    #print(f"STAPLE found {len(peaks)} beats")

    beats2, property = find_peaks(np.append(predictions, []), height=0.9, distance=15)
    #print(f"Fusion found {len(beats2)} beats with find_peaks")

    predictions_m = moving_conv_filter(predictions * 65000)
    pred_peaks, property = find_peaks(predictions_m, height=20000, distance=15)
    #print(f"Fusion found {len(pred_peaks)} beats with MCF")

    predictions_m = moving_avg_filter(predictions * 65000)
    pred_peaks2, property = find_peaks(predictions_m, height=20000, distance=15)
    #print(f"Fusion found {len(pred_peaks)} beats with MAF")

    return [len(peaks), beats1, len(beats2), len(pred_peaks), len(pred_peaks2)]


def get_peaks(annotations, signal):
    match = [match for match in annotations if signal.split('/')[-1][0:4] in match]  # ------------- / -------------------
    print(signal)
    print(f"match = {match}")
    if len(match) == 1:
        #print("found matching annotation")
        return load_npy(match[0])
    else:
        print("check your annotation naming")
        exit()


def calculate_stats(result_dict):
    stats_dict = {}
    for model_type in result_dict.keys():
        convert_array = np.array(result_dict[model_type])
        for set in convert_array:
            for i in range(1, len(set)):
                set[i] = abs(set[0] - set[i])

        #print(convert_array)
        std_array = np.std(convert_array, axis=0)
        #print(std_array)

        mean_array = np.mean(convert_array, axis=0)
        #print(mean_array)
        stats_dict[model_type] = [mean_array[1:], std_array[1:]]

    return stats_dict


def init_excel_file(_path):
    # init excel file and insert first entry
    if not os.path.isfile(_path):
        workbook = opx.Workbook(_path)

    else:
        workbook = opx.load_workbook(_path)
        workbook.remove(workbook.active)
        workbook.create_sheet()

    workbook.save(_path)
    workbook.close()


def write_headers(_path, _headers):
    workbook = opx.load_workbook(_path)
    worksheet = workbook.active

    # write headers
    current_row = len(worksheet["A"]) + 1
    for i in range(len(_headers)):
        current_cell = worksheet.cell(row=current_row, column=i + 1)
        current_cell.value = _headers[i]

    workbook.save(_path)
    workbook.close()


def append_to_excel(_path, _data):
    # appending to existing excel file
    workbook = opx.load_workbook(_path)
    worksheet = workbook.active

    # append any entry
    current_row = len(worksheet["A"]) + 1
    for i, model_type in enumerate(_data.keys()):
        current_cell = worksheet.cell(row=current_row + i, column=1)
        current_cell.value = model_type
        for j in range(len(_data[model_type][0])):
            current_cell = worksheet.cell(row=current_row + i, column=j*2 + 2)
            current_cell.value = _data[model_type][0][j]
            current_cell = worksheet.cell(row=current_row + i, column=j*2 + 3)
            current_cell.value = _data[model_type][1][j]

    workbook.save(_path)
    workbook.close()


def export_to_excel(stats):
    parent_dir = os.path.abspath(os.path.join("../.."))
    file_path = f"../../out/heartbeat_delta"  # ------------------------------ FILE PATH ------------------------------------

    excel_path = file_path + ".xlsx"

    headers = ["Model Typ", "MEAN Heartbeat-delta", "STD Heartbeat-delta", "delta others:"]

    init_excel_file(excel_path)
    write_headers(excel_path, headers)
    append_to_excel(excel_path, stats)


def main():
    signal_path = "../../../../../work/y0088166/data/merged/*"
    annotation_path = "../../../../../work/y0088166/data/annotations/*"

    signals = glob.glob(signal_path)
    annotations = glob.glob(annotation_path)

    models_dict = get_models_dict()
    #print(signals)
    #print(annotations)
    #print(models_dict.keys())

    result_dict = {}

    for signal in signals:
        print(f"MAIN: ===========> Testing data {signal}")
        fusion_input = get_fusion_input(signal)
        peaks = get_peaks(annotations, signal)

        for key in models_dict.keys():
            for value in models_dict[key]:
                result_key = value.split('/')[-1]  # ------------- / -------------------
                result_key = key + "_" + result_key.split('_')[0] + "_" + result_key.split('_')[1] + "_" + result_key.split('_')[2]
                if result_key not in result_dict.keys():
                    result_dict[result_key] = []

                model = load_model(value)

                if type(model.input_shape) is tuple:
                    x_input = fusion_input[model.input_shape[2] - 1]
                else:
                    x_input = [fusion_input[0], fusion_input[2]]

                predictions = predict(model, x_input)

                result_dict[result_key].append(predictions2beats(predictions, peaks))

    result_stats = calculate_stats(result_dict)

    export_to_excel(result_stats)


if __name__ == "__main__":
    main()
