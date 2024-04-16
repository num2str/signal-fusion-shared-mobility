import numpy as np
import openpyxl as opx
import os.path as path
import os
import glob
import pickle


ALL_TESTS_FOLDER_PATH = "../../out_alt/test/*_results.xlsx"
EXCEL_PATH_OUTPUT = "../../out_alt/fazit_all_tests"
ALL_TESTS_PICKLE_OUTPUT = '../../out_alt/training_dict.pkl'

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
    for i in range(len(_data)):
        for j in range(len(_data[i])):
            current_cell = worksheet.cell(row=current_row + i, column=j + 1)
            current_cell.number_format = '0.00'
            current_cell.value = str(_data[i][j]).replace('.', ',')
            #print(type(_data[i][j]))
            #current_cell.value = _data[i][j].replace('.', ',')

    workbook.save(_path)
    workbook.close()


def export_to_excel(stats):

    parent_dir = path.abspath(path.join("../.."))
    file_path = EXCEL_PATH_OUTPUT

    excel_path = file_path + ".xlsx"

    if path.isfile(excel_path):
        os.remove(excel_path)

    sheet_name = f"Fazit"

    headers = ["Testdata", "MIN Precision", "MAX Precision", "MEAN Precision", "MIN RECALL", "MAX RECALL", "MEAN RECALL",
               "MIN Score", "MAX Score", "MEAN Score"]

    init = init_excel_file(excel_path)
    write_headers(excel_path, headers)
    append_to_excel(excel_path, stats)


def calc_stats(values, stats):
    while None in values:
        values.remove(None)
    stats.append(min(values))
    stats.append(max(values))
    stats.append(np.around(np.mean(np.array(values)), decimals=2))
    return stats


def read_values(book_path):

    stats = [book_path.split('/')[-1]]

    wb = opx.load_workbook(book_path)
    ws = wb.active

    precision = 0
    recall = 0
    score = 0

    for row_index, row in enumerate(ws.values):
        for col_index, value in enumerate(row):
            if value == "PRECISION":
                precision = (row_index+1, col_index+1)
            if value == "RECAL" or value == "RECALL":
                recall = (row_index+1, col_index+1)
            if value == "F1-Score":
                score = (row_index+1, col_index+1)

    if precision:
        values = [ws.cell(row=row, column=precision[1]).value for row in range(precision[0] + 1, len(ws['A']) + 1)]
        stats = calc_stats(values, stats)

    if recall:
        values = [ws.cell(row=row, column=recall[1]).value for row in range(recall[0] + 1, len(ws['A']) + 1)]
        stats = calc_stats(values, stats)

    if score:
        values = [ws.cell(row=row, column=score[1]).value for row in range(score[0] + 1, len(ws['A']) + 1)]
        stats = calc_stats(values, stats)

    wb.close()

    return stats


def read_values_for_dict(book_path):

    stats = [book_path.split('/')[-1]]

    wb = opx.load_workbook(book_path)
    ws = wb.active

    precision = 0
    recall = 0
    score = 0

    for row_index, row in enumerate(ws.values):
        for col_index, value in enumerate(row):
            if value == "PRECISION" or value == 'PPV':
                precision = (row_index+1, col_index+1)
            if value == "RECAL" or value == "RECALL" or value == 'SSV':
                recall = (row_index+1, col_index+1)
            if value == "F1-Score" or value == 'Score':
                score = (row_index+1, col_index+1)

    if precision:
        precision_values = [ws.cell(row=row, column=precision[1]).value for row in range(precision[0] + 1, len(ws['A']) + 1)]

    if recall:
        recall_values = [ws.cell(row=row, column=recall[1]).value for row in range(recall[0] + 1, len(ws['A']) + 1)]

    if score:
        score_values = [ws.cell(row=row, column=score[1]).value for row in range(score[0] + 1, len(ws['A']) + 1)]

    wb.close()

    return [precision_values, recall_values, score_values]


def main():
    books = glob.glob(ALL_TESTS_FOLDER_PATH)
    #print(books)
    stats = []
    training_dict = {}

    for book in books:
        stats.append((read_values(book)))
        training_dict[book] = read_values_for_dict(book)

    with open(ALL_TESTS_PICKLE_OUTPUT, 'wb') as fp:
        pickle.dump(training_dict, fp)
        print('dictionary saved successfully to file')

    #print(stats)

    export_to_excel(stats)

    print("=== ALL DONE & xlsx created ===")


if __name__ == "__main__":
    main()
