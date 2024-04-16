# import xlsxwriter as xls
import openpyxl as opx
import os.path as path


def signal_selection(no_sig, sel=0):
    print(no_sig)
    if no_sig == 1:
        channels = [sel]
    elif no_sig == 2:
        channels = [0, 1]
    elif no_sig == 3:
        channels = [0, 1, 2]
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
    current_row = len(worksheet["A"]) + 1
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
    current_row = len(worksheet["A"]) + 1
    for i in range(len(_data)):
        current_cell = worksheet.cell(row=current_row, column=i + 1)
        current_cell.value = _data[i]

    workbook.save(_path)
    workbook.close()


def export_to_excel(data, r_type, condition, model_name, channels, voter=False):

    parent_dir = path.abspath(path.join("../.."))
    channels_representation = "-".join(str(channel) for channel in channels)
    folder_path = f"{parent_dir}/out/test/"
    relative_file_path = f"{r_type}_{condition}_{model_name}_{channels_representation}_results"
    file_path = folder_path + relative_file_path

    print(f"[LOG][EXPORT_TO_EXCEL]: Exporting to {file_path}")

    if voter:
        excel_path = file_path + "_voter.xlsx"
    else:
        excel_path = file_path + ".xlsx"

    sheet_name = f"{r_type}"

    headers = ["Postprocessing", "Dataset", "Channel", "TP", "FP", "TN", "FN", "PRECISION", "RECAL", "F1-Score"]

    init = init_excel_file(excel_path, sheet_name)
    if init:
        assert len(headers) == len(data)
        write_headers(excel_path, sheet_name, headers)
    append_to_excel(excel_path, sheet_name, data)


def group_by_increasing_index(array):
    result = [[array[0]]]

    for i in range(1, len(array)):
        if array[i - 1] + 1 == array[i]:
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
    fourier_transform = fourier_transform[range(int(l / 2))]
    fourier_transform = abs(fourier_transform)

    tp_count = l
    values = np.arange(int(tp_count / 2))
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
    import numpy as np
    import sys

    np.set_printoptions(threshold=sys.maxsize)

    assert len(predict_val) == len(true_val)

    tn, fp, fn, tp = confusion_matrix(true_val, predict_val).ravel()

    # calculate gross and average sensitivityre (RECALL)
    ssv = round((tp / (tp + fn)) * 100, 2)
    # sens_avg = round(sens_gross / len(predict_val), 2)

    # calculate gross and average positive predicted value (PRECISION)
    ppv = round((tp / (tp + fp)) * 100, 2)
    # ppv_avg = round(ppv_gross / len(predict_val), 2)

    # calculate overall performance score
    score = round((ssv + ppv) / 2, 2)
    # f1 score is better
    score = round(2 * ppv * ssv / (ppv + ssv), 2)

    data = [tp, fp, tn, fn, ppv, ssv, score]

    print("\n#----- PERFORMANCE SCORES -----#")
    print(f"Accuracy: {round(eval_val[1], 2)} - Loss: {round(eval_val[0], 5)}")
    print(f"TP: {tp} - FP: {fp} - TN: {tn} - FN: {fn}")
    print(f"Sensitivity: {ssv}")
    print(f"PPV: {ppv}")
    print(f"Overall score (F1): {score}")
    print("#------------------------------#")

    return data
