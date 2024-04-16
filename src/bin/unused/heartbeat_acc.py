import glob
import os
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping
from tensorflow.keras.models import load_model, Model
import config_heartbeat_acc as config
from scipy.signal import find_peaks
import openpyxl as opx
import pickle


def load_npy(path):
    return np.load(path)


def predict(model, x_test):
    probabilities = model.predict(x=x_test)

    return probabilities


def window_slicer(ecg_data, ppg_data):
    num_windows = int((len(ecg_data) - config.WINDOW_SIZE) / config.OVERLAP)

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


# just my first idea for beatsdetection, but probably bad
def my_count_beats(predictions):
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
    conv = config.CONV_FILTER_MASK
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

    ref_ecg = signal_data[:, config.ID_REF]
    ecg = signal_data[:, config.ID_ECG]
    ppg = signal_data[:, config.ID_PPG]
    acc_x = signal_data[:, config.ID_ACCX]
    acc_y = signal_data[:, config.ID_ACCY]
    acc_z = signal_data[:, config.ID_ACCZ]

    acc = handle_acc(acc_x, acc_y, acc_z)

    return window_slicer(ecg, ppg), acc


def get_models_dict():
    model_path = "../../out/*"
    model_folder = glob.glob(model_path)

    model_dict = {}

    for folder in model_folder:
        if os.path.isdir(f"{folder}/train"):
            models = glob.glob(f"{folder}/train/*chandra*")
            models = [model for model in models if '.txt' not in model]
            model_dict[folder.split('/')[-1]] = models  # ------------- / -------------------

    return model_dict


def predictions2beats(predictions, peaks):
    beats1 = my_count_beats(predictions)
    # print(f"Fusion found {beats1} beats")
    # print(f"STAPLE found {len(peaks)} beats")

    beats2, property = find_peaks(np.append(predictions, []), height=config.JUST_FIND_PEAK_MIN_HEIGHT,
                                  distance=config.MIN_PEAK_DIST)
    # print(f"Fusion found {len(beats2)} beats with find_peaks")

    predictions_m = moving_conv_filter(predictions)
    pred_peaks, property = find_peaks(predictions_m, height=config.MVG_FILTER_FIND_PEAK_MIN_HEIGHT,
                                      distance=config.MIN_PEAK_DIST)
    # print(f"Fusion found {len(pred_peaks)} beats with MCF")

    predictions_m = moving_avg_filter(predictions)
    pred_peaks2, property = find_peaks(predictions_m, height=config.MVG_FILTER_FIND_PEAK_MIN_HEIGHT,
                                       distance=config.MIN_PEAK_DIST)
    # print(f"Fusion found {len(pred_peaks)} beats with MAF")

    predictions_bin = np.where(predictions < 0.5, 0, 1)
    predictions_n2 = moving_avg_filter(predictions_bin)
    pred_peaks3, property = find_peaks(predictions_n2, height=0.5, distance=8)
    # print(f"Fusion found {len(pred_peaks)}/{len(peaks)} beats with better MAF")

    return [len(peaks), beats1, len(beats2), len(pred_peaks), len(pred_peaks2), len(pred_peaks3)]


def get_peaks(annotations, signal):
    match = [match for match in annotations if
             signal.split('/')[-1][0:4] in match]  # ------------- / -------------------
    if len(match) == 1:
        return load_npy(match[0])
    else:
        print("check your annotation naming")
        exit()


def calculate_stats(result_dict):
    stats_dict = {}
    for model_type in result_dict.keys():
        convert_array = np.array(result_dict[model_type])
        convert_array2 = np.array(result_dict[model_type], dtype=np.float64)
        for set in convert_array:
            for i in range(1, len(set)):
                set[i] = abs(set[0] - set[i])

        for set in convert_array2:
            for i in range(1, len(set)):
                set[i] = 1 - abs(set[i] - set[0]) / (set[0])

        std_array = np.around(np.std(convert_array, axis=0), decimals=2)
        std_array2 = np.around(np.std(convert_array2, axis=0), decimals=2)

        mean_array = np.around(np.mean(convert_array, axis=0), decimals=2)
        mean_array2 = np.around(np.mean(convert_array2, axis=0), decimals=2)
        stats_dict[model_type] = [mean_array[1:], mean_array2[1:], std_array[1:], std_array2[1:]]

    return stats_dict


def init_excel_file(_path):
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

    current_row = len(worksheet["A"]) + 1
    for i in range(len(_headers)):
        current_cell = worksheet.cell(row=current_row, column=i + 1)
        current_cell.value = _headers[i]

    workbook.save(_path)
    workbook.close()


def append_to_excel(_path, _data):
    workbook = opx.load_workbook(_path)
    worksheet = workbook.active

    current_row = len(worksheet["A"]) + 1
    for i, model_type in enumerate(_data.keys()):
        current_cell = worksheet.cell(row=current_row + i, column=1)
        current_cell.value = model_type
        for j in range(len(_data[model_type][0])):
            current_cell = worksheet.cell(row=current_row + i, column=j * 5 + 2)
            # current_cell.number_format = '0.00'
            current_cell.value = str(_data[model_type][0][j]).replace('.', ',')

            current_cell = worksheet.cell(row=current_row + i, column=j * 5 + 3)
            # current_cell.number_format = '0.00'
            current_cell.value = str(_data[model_type][1][j]).replace('.', ',')

            current_cell = worksheet.cell(row=current_row + i, column=j * 5 + 4)
            # current_cell.number_format = '0.00'
            current_cell.value = str(_data[model_type][2][j]).replace('.', ',')

            current_cell = worksheet.cell(row=current_row + i, column=j * 5 + 5)
            # current_cell.number_format = '0.00'
            current_cell.value = str(_data[model_type][3][j]).replace('.', ',')

    workbook.save(_path)
    workbook.close()


def export_to_excel(stats):
    parent_dir = os.path.abspath(os.path.join("../.."))
    file_path = config.XLSX_FILELOCATION

    excel_path = file_path + ".xlsx"

    headers = config.XLSX_HEADERS

    init_excel_file(excel_path)
    write_headers(excel_path, headers)
    append_to_excel(excel_path, stats)


def combined(basic, sbsf, kbsf):
    assert len(basic) == len(sbsf) == len(kbsf)

    sum_predictions = np.array([basic, sbsf, kbsf]).mean(axis=0)
    # sum_predictions = np.array([1 if sp >= 2 else 0 for sp in sum_predictions])

    return sum_predictions


def add_combined_results_to_dict(result_dict, predictions_for_combine_array, key, peaks):
    while len(predictions_for_combine_array) > 0:
        trained_model_on_dataset = predictions_for_combine_array[0]
        naming_key = '_'.join(trained_model_on_dataset[0].split('_')[3:])

        basic = 0
        sbsf = 0
        kbsf = 0

        entry_to_remove = []

        for prediction in predictions_for_combine_array:
            if naming_key in prediction[0]:
                if 'basic' in prediction[0]:
                    basic = prediction[1]
                    entry_to_remove.append(prediction)
                elif 'sbsf' in prediction[0]:
                    sbsf = prediction[1]
                    entry_to_remove.append(prediction)
                elif 'kbsf' in prediction[0]:
                    kbsf = prediction[1]
                    entry_to_remove.append(prediction)
                else:
                    print('Something is wrong with your modelnaming or there are not enough trained models')
                    exit()

        result_key = key + '_combined' + "_" + '_'.join(trained_model_on_dataset[0].split('_')[3])
        if result_key not in result_dict.keys():
            result_dict[result_key] = []
        result_dict[result_key].append(predictions2beats(combined(basic, sbsf, kbsf), peaks))

        predictions_for_combine_array.remove(entry_to_remove[0])
        predictions_for_combine_array.remove(entry_to_remove[1])
        predictions_for_combine_array.remove(entry_to_remove[2])

    return result_dict


def acc_impact(acc, predictions, peaks, threshold):
    #print(len(predictions))
    time_array = np.ones(len(acc))
    offset = 10
    faktor = 2
    for index, value in enumerate(acc):
        if value >= threshold:
            i = int((index - 250) / 20) - offset if int((index - 250) / 20) - offset >= 0 else 0
            predictions[i: i + 25 * faktor] = 0
            time_array[index - offset * 20: index - offset * 20 + config.WINDOW_SIZE * faktor] = 0
            peaks = np.setdiff1d(peaks,
                                 np.arange(index - offset * 20, index - offset * 20 + config.WINDOW_SIZE * faktor, 1))

    rest_time = [x for x in time_array if x == 1]
    print(f'rest_time: {int(len(rest_time) / 500 / 60)} min {len(rest_time) / 500 % 60} s')
    return predictions, peaks, len(rest_time)


def handle_acc(acc_x, acc_y, acc_z):
    acc = np.array([np.float32(acc_x), np.float32(acc_y), np.float32(acc_z)])
    for i in range(len(acc)):
        acc[i] = acc[i] / 65536 * 7.2
        acc[i] = acc[i] - np.mean(acc[i])
        acc[i] = np.absolute(acc[i])

    acc_sum = np.sum(acc, axis=0)

    # plot_all([acc[0], acc[1], acc[2], acc_sum])
    return acc_sum


def main():
    signal_path = config.SIGNAL_FILELOCATION
    annotation_path = config.ANNOTATIONS_FILELOCATION

    signals = glob.glob(signal_path)
    annotations = glob.glob(annotation_path)

    models_dict = get_models_dict()
    # print(signals)
    # print(annotations)
    # print(models_dict.keys())
    # exit()  # <------------------- !!!
    result_dict = {}
    time_dict = {}

    for signal in signals:
        print(f"MAIN: ===========> Testing data {signal}")
        fusion_input, acc = get_fusion_input(signal)
        peaks = get_peaks(annotations, signal)

        for key in models_dict.keys():

            if key.split('_')[0] not in signal:  # <-------------------- NAMING FILTER!!!!!! -------------------------
                continue

            predictions_for_combine_array = []

            for value in models_dict[key]:
                result_key = value.split('/')[-1]  # ------------- / -------------------
                result_key = key + "_" + result_key.split('_')[0] + "_" + result_key.split('_')[1] + "_" + \
                             result_key.split('_')[2] + "_" + result_key.split('_')[3]
                if result_key not in result_dict.keys():
                    result_dict[result_key] = []

                model = load_model(value)

                print(f'model to load: {value}')
                print(f'result_key: {result_key}')
                print(f'model_input_shape: {model.input_shape}\n')

                # if type(model.input_shape) is tuple:  # --------------- old funzt nicht mit ppg
                #    x_input = fusion_input[model.input_shape[2] - 1]
                # else:
                #    x_input = [fusion_input[0], fusion_input[2]]

                if result_key.split('_')[3] == 'K1':
                    if result_key.split('_')[4] == '0':
                        x_input = fusion_input[0]
                    else:
                        x_input = fusion_input[2]
                else:
                    if type(model.input_shape) is tuple:
                        x_input = fusion_input[model.input_shape[2] - 1]
                    else:
                        x_input = [fusion_input[0], fusion_input[2]]

                predictions = predict(model, x_input)

                predictions, peaks, rest_time = acc_impact(acc, predictions, peaks, 1)  # 0.2 für ampeln
                if signal not in time_dict.keys():
                    time_dict[signal.split('/')[-1]] = rest_time

                predictions_for_combine_array.append([value.split('/')[-1], predictions])

                result_dict[result_key].append(predictions2beats(predictions, peaks))

            result_dict = add_combined_results_to_dict(result_dict, predictions_for_combine_array, key, peaks)

            # break  # <------------- !!!! TEST !!!!
        # break  # <------------- !!!! TEST !!!!

    with open('../../out/result_dict_acc1.pkl', 'wb') as fp:
        pickle.dump(result_dict, fp)
        print('dictionary saved successfully to file')

    result_stats = calculate_stats(result_dict)

    # print(result_stats)

    export_to_excel(result_stats)

    for signal in time_dict.keys():
        print(f'{signal}\t{time_dict[signal]}')

    print("\n=== ALL DONE ===")


if __name__ == "__main__":
    main()
