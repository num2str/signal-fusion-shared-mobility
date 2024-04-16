import os.path as path
import os
import argparse
import numpy
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
from sklearn.preprocessing import minmax_scale


def run(sub, r_type):

    parent_dir = path.abspath(path.join("../.."))
    path_to = f'{parent_dir}/data/preprocessed/test/{r_type}/test_{sub}_x.npy'
    data = numpy.load(path_to)

    x1 = data[:][:, 0]
    x2 = 0
    x3 = data[:][:, 2]
    x4 = 0
    """
    x2 = data[0][:, 1]
    x3 = data[0][:, 2]
    x4 = data[0][:, 3]
    """
    trans = "lenkend" if r_type == "motion" else "ruhig sitzend"

    plt.subplots_adjust(0.05, 0.06, 0.98, 0.96, None, 0.35)

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4)

    ax1.plot(x1, 'xkcd:navy')
    ax1.set_title(f"Proband #{sub}, Signal: ECG - {trans}", fontweight="bold", fontsize=14)
    ax1.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax1.set_xticklabels([])
    ax1.set_ylabel("Amplitude [μV]", fontsize=13)

    ax2.plot(x2, 'xkcd:navy')
    ax2.set_title(f"Proband #{sub}, Signal: BCG - {trans}", fontweight="bold", fontsize=14)
    ax2.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax2.set_xticklabels([])
    ax2.set_ylabel("Amplitude [μV]", fontsize=13)

    ax3.plot(x3, 'xkcd:navy')
    ax3.set_title(f"Proband #{sub}, Signal: PPG - {trans}", fontweight="bold", fontsize=14)
    ax3.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax3.set_xticklabels([])
    ax3.set_ylabel("Amplitude [μV]", fontsize=13)

    ax4.plot(x4, 'xkcd:navy')
    ax4.set_title(f"Proband #{sub}, Signal: iPPG - {trans}", fontweight="bold", fontsize=14)
    ax4.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax4.set_xticklabels([])
    ax4.set_ylabel("Amplitude [μV]", fontsize=13)

    plt.show()


def argument_parser():
    parser = argparse.ArgumentParser(description='This script is for plotting signal data.')
    parser.add_argument('file', type=str, help='Choose a testsubject, e.g "0330"')
    parser.add_argument('record_type', type=str, help='Determines the record type, e.g. "motion" or "rest"')

    params = parser.parse_args()

    return params


if __name__ == "__main__":

    p = argument_parser()

    subject = p.file
    record_type = p.record_type

    run(subject, record_type)