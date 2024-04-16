import os.path as path
import os
import argparse
import numpy
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
from sklearn.preprocessing import minmax_scale


"""
start AND end NEED TO BE SET TO THE GIVEN VALUES; 
OTHERWISE set_xlim() NEEDS TO BE ADAPTED;

"""

start = 54000
end = 56000


def plot_signals(signal, sub, r_type, s, e):

    trans = "lenkend" if r_type == "motion" else "ruhig sitzend"

    minutes = int((e - s) / (250 * 60))

    plt.subplots_adjust(0.05, 0.06, 0.98, 0.96, None, 0.35)

    fig, (ax1, ax2, ax3, ax4, ax5, ax6) = plt.subplots(6)

    ax1.plot(minmax_scale(signal[0][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax1.set_title(f"Proband #{sub}, Signal: EKG-REF - {trans}", fontweight="bold", fontsize=14)
    ax1.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax1.set_xticklabels([])
    ax1.set_xlim(s, e - s)
    ax1.set_ylabel("Amplitude [μV]", fontsize=13)

    ax2.plot(minmax_scale(signal[1][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax2.set_title(f"Proband #{sub}, Signal: EKG - {trans}", fontweight="bold", fontsize=14)
    ax2.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax2.set_xticklabels([])
    ax2.set_xlim(s, e - s)
    ax2.set_ylabel("Amplitude [μV]", fontsize=13)

    ax3.plot(minmax_scale(signal[2][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax3.set_title(f"Proband #{sub}, Signal: BKG-V - {trans}", fontweight="bold", fontsize=14)
    ax3.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax3.set_xticklabels([])
    ax3.set_xlim(s, e - s)
    ax3.set_ylabel("Amplitude [μV]", fontsize=13)

    ax4.plot(minmax_scale(signal[3][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax4.set_title(f"Proband #{sub}, Signal: PPG - {trans}", fontweight="bold", fontsize=14)
    ax4.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax4.set_xticklabels([])
    ax4.set_xlim(s, e - s)
    ax4.set_ylabel("Amplitude [μV]", fontsize=13)

    ax5.plot(minmax_scale(signal[4][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax5.set_title(f"Proband #{sub}, Signal: iPPG - {trans}", fontweight="bold", fontsize=14)
    ax5.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax5.set_xticklabels([])
    ax5.set_xlim(s, e - s)
    ax5.set_ylabel("Amplitude [μV]", fontsize=13)

    ax6.plot(minmax_scale(signal[5][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    ax6.set_title(f"Proband #{sub}, Signal: BKG-M - {trans}", fontweight="bold", fontsize=14)
    ax6.tick_params(direction="in", width=1, length=6, right=True, top=True)
    #ax6.set_xticklabels([])
    ax6.set_xlim(s, e - s)
    ax6.set_ylabel("Amplitude [μV]", fontsize=13)
    ax6.set_xlabel("Zeit [Samples]", fontsize=13)


    #ax6.set_xticks([s, ((e - s) / 2) - ((e - s) / 4), (e - s) / 2, ((e - s) / 2) + ((e - s) / 4), (e - s)])
    #ax6.set_xticklabels([0, str((minutes / 2) - (minutes / 4)), str(minutes / 2),
    #                    str((minutes / 2) + (minutes / 4)), minutes])

    plt.show()


def overlap_plot(signals, s, e):

    print(f"Anzahl Signale: {len(signals)}")
    plt.plot(minmax_scale(signals[0][s:e], feature_range=(-1, 1)), 'xkcd:navy')
    plt.plot(minmax_scale(signals[3][s:e], feature_range=(-1, 1)), 'xkcd:crimson')
    plt.xlabel("Zeit [Samples]", fontsize=13)
    plt.ylabel("Amplitude [μV]", fontsize=13)
    plt.show()


def check_for_file(f):

    return os.path.isfile(f)


def run(sub, r_type, s, e):

    if s is None:
        s = start

    if e is None:
        e = start + end

    # get all signals
    signals = []

    two_levels = path.abspath(path.join("../.."))

    """
    you can select signals by commenting out "signals.append(signal)
    """

    # [0] ecg reference
    ecg_ref_signal = f"{two_levels}/data/raw/REF/{sub}_ref_{r_type}.npy"
    ecg_ref_signal = numpy.load(ecg_ref_signal)
    signals.append(ecg_ref_signal)

    # [1] ecg steering wheel
    ecg_signal = f"{two_levels}/data/raw/ECG/{sub}_ecg_{r_type}.npy"
    ecg_signal = numpy.load(ecg_signal)
    signals.append(ecg_signal)

    # [2] Visseiro
    bcg_signal_1 = f"{two_levels}/data/raw/BCGV/{sub}_bcgv_{r_type}.npy"
    if check_for_file(bcg_signal_1):
        bcg_signal_1 = numpy.load(bcg_signal_1)
        signals.append(bcg_signal_1)

    # [3] ppg
    ppg_signal = f"{two_levels}/data/raw/PPG/{sub}_ppg_{r_type}.npy"
    if check_for_file(ppg_signal):
        ppg_signal = numpy.load(ppg_signal)
        signals.append(ppg_signal)

    # [4] ippg
    ippg_signal = f"{two_levels}/data/raw/IPPG/{sub}_ippg_{r_type}.npy"
    if check_for_file(ippg_signal):
        ippg_signal = numpy.load(ippg_signal)
        signals.append(ippg_signal)

    # [5] Murata
    bcg_signal_2 = f"{two_levels}/data/raw/BCGM/{sub}_bcgm_{r_type}.npy"
    if check_for_file(bcg_signal_2):
        bcg_signal_2 = numpy.load(bcg_signal_2)
        signals.append(bcg_signal_2)
    """
    you can switch by commenting out the not used function
    """

    # plot_signals(signals, sub, r_type, s, e)
    overlap_plot(signals, s, e)


def argument_parser():
    parser = argparse.ArgumentParser(description='This script is for plotting signal data.')
    parser.add_argument('file', type=str, help='Choose a testsubject, e.g "0330"')
    parser.add_argument('record_type', type=str, help='Determines the record type, e.g. "motion" or "rest"')

    """
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('-o', action='store_true', help='Overlay mode')
    mode.add_argument('-n', action='store_true', help='Normale mode')
    """

    parser.add_argument('--start_sample', type=int, help='Starting sample for window')
    parser.add_argument('--end_sample', type=int, help='Ending sample for window')

    params = parser.parse_args()

    return params


if __name__ == "__main__":

    p = argument_parser()

    subject = p.file
    record_type = p.record_type
    start_sample = p.start_sample
    end_sample = p.end_sample

    run(subject, record_type, start_sample, end_sample)
