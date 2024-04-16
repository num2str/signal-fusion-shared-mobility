import numpy as np
import os.path as path
import argparse
from sklearn.preprocessing import minmax_scale


def _synchronize(ref, sync, i, a, t, p=0):

    if t is None:
        t = -1.0

    # normalizing
    norm_ref_sig = minmax_scale(ref, feature_range=(-1, 1))
    norm_sync_sig = minmax_scale(sync, feature_range=(-1, 1))

    if i:
        # ref_min_ind = np.argmin(norm_ref_sig)
        # sync_min_ind = np.argmin(norm_sync_sig)
        print(np.where(norm_ref_sig <= t))
        ref_min_ind = np.where(norm_ref_sig <= t)[0][p]
        sync_min_ind = np.where(norm_sync_sig <= t)[0][0]
        print(f"==> ref_min_val: {norm_ref_sig[ref_min_ind]} <> {norm_sync_sig[sync_min_ind]} :sync_min_val")
        print(f"==> ref_min_ind: {ref_min_ind} <> {sync_min_ind} :sync_min_ind")
    else:
        # ref_min_ind = np.argmax(norm_ref_sig)
        # print(np.where(norm_ref_sig >= t)[0])
        ref_min_ind = np.where(norm_ref_sig >= t)[0][p]
        sync_min_ind = np.where(norm_sync_sig >= t)[0][0]
        print(f"==> ref_max_val: {norm_ref_sig[ref_min_ind]} <> {norm_sync_sig[sync_min_ind]} :sync_max_val")
        print(f"==> ref_max_ind: {ref_min_ind} <> {sync_min_ind} :sync_max_ind")

    if ref_min_ind > sync_min_ind:
        # add zero segment to start of signal to be synchronized
        # signal is shifted to the right
        print("==> SHIFTING RIGHT.")
        zero_segment = np.zeros(shape=ref_min_ind - sync_min_ind, dtype=np.float64)
        norm_synced_sig = np.insert(norm_sync_sig, 0, zero_segment)
    elif ref_min_ind < sync_min_ind:
        # signal is shifted to the left
        print("==> SHIFTING LEFT.")
        norm_synced_sig = norm_sync_sig[sync_min_ind - ref_min_ind:]
    else:
        print("==> NO SHIFT: SIGNALS ALREADY SYNCHRONIZED.")
        norm_synced_sig = norm_sync_sig

    if i:
        assert ref_min_ind == np.where(norm_synced_sig <= t)[0][0]
    else:
        assert ref_min_ind == np.where(norm_synced_sig >= t)[0][0]

    return norm_ref_sig, norm_synced_sig


def run(sub, sig, r_type, mi, ma, t, p):

    two_levels = path.abspath(path.join("../../"))

    # get ecg reference as base signal
    ecg_ref_signal_path = f"{two_levels}/data/raw/REF/{sub}_ref_{r_type}.npy"
    ecg_ref_signal = np.load(ecg_ref_signal_path)

    # get signal to be synchronized
    sync_signal_path = f"{two_levels}/data/raw/{sig.upper()}/{sub}_{sig}_{r_type}.npy"
    sync_signal = np.load(sync_signal_path)
    print("> DATA LOADED [x]")

    print(f"> SYNCHRONIZING {sig.upper()} {r_type.upper()} [~]")
    _, synced_signal = _synchronize(ecg_ref_signal, sync_signal, mi, ma, t, p)

    print(f"> SYNCHRONIZING {sig.upper()} {r_type.upper()} [x]\n> SAVING [~]")
    np.save(sync_signal_path, synced_signal)
    print("> DONE.")


def _argument_parser():
    parser = argparse.ArgumentParser(description='This script cuts and merges signals for further processing.')
    parser.add_argument('subject', type=str, help='Choose a test subject, e.g "0330"')
    parser.add_argument('signal', type=str, help='Pick signal for synchronization')
    parser.add_argument('record_type', metavar="rtype", type=str, help='Determines the record type, e.g. "motion"'
                                                                       ' or "rest"')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--min', action='store_true')
    group.add_argument('--max', action='store_true')
    parser.add_argument('--t', type=float, help='Threshold to find anchor sample')
    parser.add_argument('--p', type=int, help='Choose peak for synchronization', default=0)

    params = parser.parse_args()

    return params


if __name__ == "__main__":

    par = _argument_parser()
    run(par.subject, par.signal, par.record_type, par.min, par.max, par.t, par.p)
