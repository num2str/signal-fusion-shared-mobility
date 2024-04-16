import numpy
import argparse
import os
import os.path as path


def remove_delay(signal, off_set):
    """
    :param signal: signal for delay removal
    :param off_set: int, delayed peak of the signal in accordance to the reference signal [samples]
    :return: corrected signal


    """
    l_bound = signal[:off_set][::-1]
    sync_signal = signal[off_set:]
    sync_signal = numpy.append(sync_signal, l_bound, 0)

    return sync_signal


def run(sub, sig, r_type, off_set):

    parent_dir = path.abspath(path.join("../.."))

    signal_path = f"{parent_dir}/data/raw/{sig.upper()}/{sub}_{sig}_{r_type}.npy"
    signal = numpy.load(signal_path)
    print("> DATA LOADED [x]")

    signal = remove_delay(signal, off_set)  # delay correction by shifting the signal to the left
    print("> DELAY CORRECTED [x]\n> SAVING [~]")
    numpy.save(signal_path, signal)
    print("> DONE.")


def argument_parser():
    parser = argparse.ArgumentParser(description='This script cuts and merges signals for further processing.')
    parser.add_argument('subject', type=str, help='Choose a test subject, e.g "0330"')
    parser.add_argument('signal', type=str, help='Pick signal for synchronization')
    parser.add_argument('record_type', metavar="rtype", type=str, help='Determines the record type, e.g. "motion"'
                                                                       ' or "rest"')
    parser.add_argument('off_set', metavar="off", type=int, help='Estimated time difference between peaks of ECG-Ref'
                                                                 'and signal to be synchronized in samples')

    params = parser.parse_args()

    return params


if __name__ == "__main__":

    p = argument_parser()
    run(p.subject, p.signal, p.record_type, p.off_set)
