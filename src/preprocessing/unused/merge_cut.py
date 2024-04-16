import numpy
import argparse
import os
import os.path as path

""" 
This script is for cutting signals to a specific length and merge n signals of the same type 
"""

_parent_dir = path.abspath(path.join("../.."))
_signal_start = 0  # default start point of signal
_signal_len = 150000  # default signal length


def get_signal_data(sub, r_type):

    ecg = f"{_parent_dir}/data/raw/ECG/{sub}_ecg_{r_type}.npy"
    if os.path.isfile(ecg):
        ecg_data = numpy.load(ecg)
    else:
        ecg_data = numpy.zeros(shape=_signal_len)
    bcgm = f"{_parent_dir}/data/raw/BCGM/{sub}_bcgm_{r_type}.npy"
    if os.path.isfile(bcgm):
        bcgm_data = numpy.load(bcgm)
    else:
        bcgm_data = numpy.zeros(shape=_signal_len)

    """        
    bcgv = f"{_parent_dir}/data/raw/BCGV/{sub}_bcgv_{r_type}.npy"
    if os.path.isfile(bcgv):
        bcgv_data = numpy.load(bcgv)
    else:
        bcgv_data = numpy.zeros(shape=_signal_len)
     """

    ppg = f"{_parent_dir}/data/raw/PPG/{sub}_ppg_{r_type}.npy"
    if os.path.isfile(ppg):
        ppg_data = numpy.load(ppg)
    else:
        ppg_data = numpy.zeros(shape=_signal_len)
    ippg = f"{_parent_dir}/data/raw/IPPG/{sub}_ippg_{r_type}.npy"
    if os.path.isfile(ippg):
        ippg_data = numpy.load(ippg)
    else:
        ippg_data = numpy.zeros(shape=_signal_len)

    sig_data = numpy.array((ecg_data, bcgm_data, ppg_data, ippg_data))
    sig_lengths = numpy.array((len(ecg_data), len(bcgm_data), len(ppg_data), len(ippg_data)))

    return sig_data, sig_lengths


def run(sub, rtype, start=None, end=None):

    all_signals, all_lengths = get_signal_data(sub, rtype)
    print(f"> ALL SIGNALS COLLECTED [x]")

    max_sig_length = numpy.max(all_lengths)
    print(f"> DETECTED MAX LENGTH: {max_sig_length}.")

    if start is None:
        start = _signal_start
    if end is None:
        end = max_sig_length

    all_in_one = numpy.zeros(shape=(end-start, len(all_signals)))
    print(all_in_one.shape)
    for s in range(len(all_signals)):

        signal = all_signals[s]
        print(f"> UNIFYING SIGNAL TO MAX LENGTH [~]")
        if len(signal) < end:
            print(f"> ADDING ZERO VECTOR TO SIGNAL [~]")
            signal = numpy.append(signal, numpy.zeros(shape=end-len(signal)))
            # print(f"> reshaped_signal: {signal}")
        elif len(signal) > end:
            print(f"> REDUCING SIGNAL LENGTH [~]")
            signal = signal[:-(len(signal)-end)]

        print(f"> CUT SIGNAL TO LENGTH: {end-start} [~]")
        cut_signal = signal[start:end]
        all_in_one[:, s] = cut_signal

    # print(f"> NEW LENGTH: {all_in_one.shape[0]}.")

    save_to = f"{_parent_dir}/data/merged/{rtype}/{sub}_{rtype}_merged.npy"
    numpy.save(save_to, all_in_one)
    print(f"> SAVING DATA TO {save_to} [~]\n> DONE.")

    # import wfdb
    # wfdb.plot_items(all_in_one)


def argument_parser():
    parser = argparse.ArgumentParser(description='This script cuts and merges signals for further processing.')
    parser.add_argument('subject', type=str, help='Choose a testsubject, e.g "0330"')
    parser.add_argument('record_type', metavar="rtype", type=str, help='Determines the record type, e.g. "motion"'
                                                                       ' or "rest"')
    parser.add_argument('--start', type=int, help='Starting sample for cutting the signal')
    parser.add_argument('--end', type=int, help='Ending sample for cutting the signal')

    # parser.print_help()

    params = parser.parse_args()

    return params


if __name__ == "__main__":

    p = argument_parser()
    run(p.subject, p.record_type, p.start, p.end)
