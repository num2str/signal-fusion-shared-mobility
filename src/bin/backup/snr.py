import numpy as np
import os
import os.path as path
from sklearn.preprocessing import minmax_scale
from res.bin import utils
import matplotlib.pyplot as plt


r_type = "rest"


def add_time_dim(sig):

    time_stamps = []

    for i in range(len(sig)):
        time_stamps.append(i*4)

    time_stamps = np.asanyarray(time_stamps)
    sig = np.asanyarray(sig)

    fit_sig = np.column_stack((time_stamps, sig))

    return fit_sig


def apply_fft(sig_data):

    fourier_transform, frequencies = utils.fft(sig_data)

    # plotting
    fig, ax = plt.subplots()

    trans = "lenkend" if r_type == "motion" else "ruhig sitzend"

    ax.set_title(f"Proband #{subject}, Signal: EKG - {trans}", fontweight="bold", fontsize=14)
    ax.plot(frequencies[1:], fourier_transform[1:])
    ax.set_xlabel('Frequenz [Hz]', fontsize=13)
    ax.set_ylabel('Amplitude [μV]', fontsize=13)

    """ax2.set_title('FFT with scipy')
    ax2.plot(freqs, np.abs(x))
    ax.set_xlabel('Frequency')
    ax.set_ylabel('Amplitude')"""

    plt.show()

    return fourier_transform


def signal_to_noise(a, axis, ddof):

    a = np.asanyarray(a)  # convert to numpy array
    m = round(a.mean(axis), 6)  # mean value
    sd = round(a.std(axis=axis, ddof=ddof), 6)  # standard deviation

    print(f"mean: {m}\nstd: {sd}")

    return np.where(sd == 0, 0, m / sd)  # mean to standard deviation ratio i.e. signal-to-noise-ratio
    #return m / sd


def run():

    import glob
    import re

    parent_dir = path.abspath(path.join("../../"))

    path_to = f'{parent_dir}/data/merged/{r_type}/'

    all_test_x = sorted(glob.glob(path_to + "*.npy"))

    for file in all_test_x:

        name = re.findall(r'[+-]?\d+', file)[0]

        print(f"current file: {name}")
        signal = np.load(file)
        norm_sig = minmax_scale(signal, feature_range=(0, 1))  # normalize signal snippet
        sq_ecg = norm_sig[:, 0]
        print(f"=>sq_ecg: {signal_to_noise(sq_ecg, 0, 0)}")
        sq_bcg = norm_sig[:, 1]
        print(f"=>sq_bcg: {signal_to_noise(sq_bcg, 0, 0)}")
        sq_ppg = norm_sig[:, 2]
        print(f"=>sq_ppg: {signal_to_noise(sq_ppg, 0, 0)}")
        sq_ippg = norm_sig[:, 3]
        print(f"=>sq_ippg: {signal_to_noise(sq_ippg, 0, 0)}")




            # fitted_signal = add_time_dim(norm_sig)

            # t = np.arange(0, (1/fr)*len(signal), 1/fr)
            # res = apply_fft(norm_sig)
        print("---------------------")


if __name__ == "__main__":
    run()
