import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
from sklearn.preprocessing import minmax_scale
import os
import re
import argparse

"""
DOES NOT WORK IN THIS CURRENT STATE
"""


def get_files(path, crt1, crt2):

    all_files = []

    for root, directories, files in path:
        for file in files:

            path_to_file = os.path.join(root, file)

            if "npy" in file and crt1 in file and crt2 in file:  # filter for criterions
                all_files.append(path_to_file)

    return all_files


def plot_files(loaded, subjects, signal, rtype,  s=0, e=30000):

    trans = "lenkend" if rtype == "motion" else "ruhig sitzend"

    minutes = int((e-s) / (250*60))

    assert len(loaded) == len(subjects)
    number_of_subplots = len(loaded)
    positions = range(1, number_of_subplots + 1)

    print(number_of_subplots)

    plt.subplots_adjust(0.05, 0.06, 0.98, 0.96, None, 0.35)

    fig = plt.figure(1)
    for k in range(number_of_subplots):
        ax = fig.add_subplot(number_of_subplots, 1, positions[k])
        ax.plot(minmax_scale(loaded[k][s:e], feature_range=(-1, 1)), 'xkcd:navy')
        ax.set_title(f"Proband #{subjects[k]}, Signal: {signal.upper()} - {trans}", fontweight="bold", fontsize=16)
        ax.tick_params(direction="in", width=1, length=6, right=True, top=True)
        ax.set_xlim(s, e - s)
        ax.set_ylabel("Amplitude [μV]", fontsize=13)
        ax.set_xlabel("Zeit [min]", fontsize=13)

        ax.set_xticks([s, ((e-s) / 2) - ((e-s) / 4), (e-s) / 2, ((e-s) / 2) + ((e-s) / 4), (e-s)])
        ax.set_xticklabels([0, str((minutes / 2) - (minutes / 4)), str(minutes / 2),
                            str((minutes / 2) + (minutes / 4)), minutes])

    plt.show()

    """
    fig, (ax1, ax2) = plt.subplots(2)
    fig.add_subplot(111, frameon=False)
    ax1.plot(minmax_scale(loaded[0][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax1.set_title(f"Proband #{subjects[0]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax1.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax1.set_xlim(s, e - s)
    ax1.set_ylabel("Amplitude [μV]")
    ax1.set_xlabel("Zeit [min]")

    x_tick_labels = [item.get_text() for item in ax1.get_xticklabels()]
    x_tick_labels[1] = 1
    x_tick_labels[int(minutes / 2)] = minutes / 2
    x_tick_labels[-1] = minutes

    ax1.set_xticklabels(x_tick_labels)

    ax2.plot(minmax_scale(loaded[1][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax2.set_title(f"Proband #{subjects[1]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax2.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax2.set_xlim(s, e - s)
    ax2.set_ylabel("Amplitude [μV]")
    ax2.set_xlabel("Zeit [min]")

    ax2.set_xticklabels(x_tick_labels)

    plt.subplots_adjust(0.05, 0.06, 0.98, 0.96, None, 0.35)
    plt.tick_params(labelcolor='none', top=False, bottom=False, left=False, right=False)
    # plt.ylabel("Amplitude [μV]")
    # plt.xlabel("Zeit [min]")
    plt.show()
    """


def plot_all_files(loaded, subjects, signal, rtype, s=0, e=150000):

    trans = "lenkend" if rtype == "motion" else "ruhig sitzend"
    minutes = int((e-s) / (250*60))

    fig, (ax1, ax2, ax3, ax4, ax5, ax6) = plt.subplots(6)
    fig.add_subplot(111, frameon=False)
    ax1.plot(minmax_scale(loaded[0][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax1.set_title(f"Proband {subjects[0]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax1.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax1.set_xticklabels([])
    ax1.set_xlim(s, e - s)

    ax2.plot(minmax_scale(loaded[1][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax2.set_title(f"Proband {subjects[1]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax2.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax2.set_xticklabels([])
    ax2.set_xlim(s, e - s)

    ax3.plot(minmax_scale(loaded[2][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax3.set_title(f"Proband {subjects[2]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax3.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax3.set_xticklabels([])
    ax3.set_xlim(s, e - s)

    ax4.plot(minmax_scale(loaded[3][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax4.set_title(f"Proband {subjects[3]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax4.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax4.set_xticklabels([])
    ax4.set_xlim(s, e - s)

    ax5.plot(minmax_scale(loaded[4][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax5.set_title(f"Proband {subjects[4]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax5.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax5.set_xticklabels([])
    ax5.set_xlim(s, e - s)

    ax6.plot(minmax_scale(loaded[5][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax6.set_title(f"Proband {subjects[5]}, Signal: {signal.upper()} - {trans}", fontweight="bold")
    ax6.tick_params(direction="in", width=1, length=6, right=True, top=True)
    ax6.set_xlim(s, e - s)

    x_tick_labels = [item.get_text() for item in ax6.get_xticklabels()]
    x_tick_labels[1] = 1
    x_tick_labels[int(minutes / 2)] = minutes / 2
    x_tick_labels[-1] = minutes
    print(x_tick_labels)
    ax6.set_xticklabels(x_tick_labels)

    plt.subplots_adjust(0.04, 0.06, 0.98, 0.96, None, 0.35)
    plt.tick_params(labelcolor='none', top=False, bottom=False, left=False, right=False)
    plt.ylabel("Amplitude [μV]")
    plt.xlabel("Zeit [min]")
    plt.show()


def argument_parser():
    parser = argparse.ArgumentParser(description='This script is for plotting signal data.')
    parser.add_argument('signal', type=str, help='Defines the signal type, e.g. "ref" or "ecg"')
    parser.add_argument('record_type', type=str, help='Determines the record type, e.g. "motion" or "rest"')
    parser.add_argument('-start_sample', type=int, help='Starting sample for window')
    parser.add_argument('-end_sample', type=int, help='Ending sample for window')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('-all', action='store_true', help='Pick whether to plot all signals or not; '
                                                         'Default is set to False', default=False)
    group.add_argument('-pick', type=str, help='Pick specific signals as simple decimal number; e.g.'
                                               ' 123 for signals 1, 2 and 3', default=0)

    params = parser.parse_args()

    return params


def run(signal, r_type, mode, picker):
    path_to = os.walk('raw')  # change dir, if necessary
    files = get_files(path_to, signal, r_type)
    # print(files)

    loaded, subjects = [], []
    for file in files:
        subjects.append(''.join(re.findall('(\d{4})_', file)))
        loaded.append(np.load(file))

    if mode:
        plot_all_files(loaded, subjects, signal, r_type)
    else:
        if picker != 0:
            indexes = [int(i)-1 for i in picker]
            plot_files([loaded[x] for x in indexes], [subjects[x] for x in indexes], signal, r_type)
        else:
            print("use either -all or -pick #, where # is a decimal number; e.g. 123 for signals 1, 2 and 3")


if __name__ == "__main__":
    p = argument_parser()
    run(p.signal, p.record_type, p.all, p.pick)



