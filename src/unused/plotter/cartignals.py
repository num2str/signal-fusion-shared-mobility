"""
This file is for creating artificial bio signals (short cartignals)
"""

import neurokit2 as nk
import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
from sklearn.preprocessing import minmax_scale


sr = 200  # sampling rate
d = 5

artificial_ecg = nk.ecg_simulate(duration=d, sampling_rate=sr, heart_rate=60)
artificial_ppg = nk.ppg_simulate(duration=d, sampling_rate=sr, heart_rate=80)

N = sr * d
yf = fft(artificial_ecg[100:])
xf = fftfreq(N, 1 / sr)

# filter_ecg = nk.signal_filter(yf, lowcut=3, method='savgol', window_size=sr, order=10)
# filter_ecg = savgol_filter(artificial_ecg, 1, 55)


fig, (ax1, ax2) = plt.subplots(2)

ax1.plot(minmax_scale(artificial_ecg[100:], feature_range=(-1, 1)), 'xkcd:navy')
ax1.tick_params(direction="in", width=1, length=6, right=True, top=True)
ax1.set_ylabel("Amplitude [μV]", fontsize=13)
ax1.set_xlabel("Zeit [Sekunden]", fontsize=13)

ax2.plot(xf[100:], np.abs(filter_ecg), 'xkcd:navy')
ax2.tick_params(direction="in", width=1, length=6, right=True, top=True)
ax2.set_ylabel("Amplitude [μV]", fontsize=13)
ax2.set_xlabel("Zeit [Sekunden]", fontsize=13)

plt.show()
