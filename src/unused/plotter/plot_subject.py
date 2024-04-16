import os.path as path
import argparse
import numpy
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
from sklearn.preprocessing import minmax_scale

start = 0
end = 100000


def plot_subject(signal, sub, s_type, s, e):

    print(f"e: {e}, s: {s}")
    minutes = int((e - s) / (250 * 60))
    seconds = int((e - s) / 250)

    plt.subplots_adjust(0.05, 0.06, 0.98, 0.96, None, 0.35)

    fig, (ax1, ax2) = plt.subplots(2)

    ax1.plot(minmax_scale(signal[0][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax1.set_title(f"Datensatz #{sub}, Signal: {s_type} - ruhig sitzend", fontweight="bold", fontsize=14)
    ax1.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax1.set_xticklabels([])
    #ax1.set_xlim(s, e - s)
    ax1.set_ylabel("Amplitude [μV]", fontsize=13)
    ax1.set_xlabel("Zeit [Samples]", fontsize=13)

    #ax1.set_xticks([s, ((e - s) / 2) - ((e - s) / 4), (e - s) / 2, ((e - s) / 2) + ((e - s) / 4), (e - s)])

    ax2.plot(minmax_scale(signal[1][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax2.set_title(f"Datensatz #{sub}, Signal: {s_type} - lenkend", fontweight="bold", fontsize=14)
    ax2.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax2.set_xticklabels([])
    #ax2.set_xlim(s, e - s)
    ax2.set_ylabel("Amplitude [μV]", fontsize=13)
    ax2.set_xlabel("Zeit [Samples]", fontsize=13)

    #ax2.set_xticks([s, ((e - s) / 2) - ((e - s) / 4), (e - s) / 2, ((e - s) / 2) + ((e - s) / 4), (e - s)])
    #ax2.set_xticklabels([0, str((minutes / 2) - (minutes / 4)), str(minutes / 2),
    #                    str((minutes / 2) + (minutes / 4)), minutes])

    plt.show()


def run(sub, sig, s, e):

    if s is None:
        s = start

    if e is None:
        e = end

    # get all signals
    signals = []

    two_levels = path.abspath(path.join("../.."))

    signal_rest = f"{two_levels}/data/raw/{sig.upper()}/{sub}_{sig}_rest.npy"
    signal_rest = numpy.load(signal_rest)
    signals.append(signal_rest)

    signal_motion = f"{two_levels}/data/raw/{sig.upper()}/{sub}_{sig}_motion.npy"
    signal_motion = numpy.load(signal_motion)
    signals.append(signal_motion)

    plot_subject(signals, sub, sig.upper(), s, e)


def argument_parser():
    parser = argparse.ArgumentParser(description='This script is for plotting signal data.')
    parser.add_argument('file', type=str, help='Choose a testsubject, e.g "0330"')
    parser.add_argument('signal_type', type=str, help='Choose signal, e.g. "ecg"')

    parser.add_argument('--start_sample', type=int, help='Starting sample for window')
    parser.add_argument('--end_sample', type=int, help='Ending sample for window')

    params = parser.parse_args()

    return params


if __name__ == "__main__":

    p = argument_parser()

    subject = p.file
    sig_type = p.signal_type
    start_sample = p.start_sample
    end_sample = p.end_sample

    run(subject, sig_type, start_sample, end_sample)