import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import argparse
from tkinter import *
from tkinter.filedialog import askopenfilename


parser = argparse.ArgumentParser()
parser.add_argument("--data", help=".txt with data", default="")
parser.add_argument("--l", help="length of the plotted data", type=int, default=None)
parser.add_argument("--f", help="filter for ecg", type=int, default=0)
args = parser.parse_args()

#data_source = args.data if args.data else 'data/15.02-V'
data_source = 'Desktop/Aufnahme_Julian/Aufnahme_' + str(args.data) + '/Aufnahme.txt' if args.data else 'Desktop/Aufnahme_Julian/Aufnahme_1/Aufnahme.txt'
data_source = 'Desktop/Aufnahme_Alex_acc/Aufnahme_25/Aufnahme.txt'

root = Tk()
data_source = askopenfilename()
root.destroy()

with open(data_source) as f:
    lines = f.readlines()
    nr = [line.split()[0] for line in lines]
    ref_ecg = [line.split()[1] for line in lines]
    ecg = [line.split()[2] for line in lines]
    ppg = [line.split()[6] for line in lines]
    acc_x = [line.split()[3] for line in lines]
    acc_y = [line.split()[4] for line in lines]
    acc_z = [line.split()[5] for line in lines]

ref_ecg = list(map(int, ref_ecg))
ecg = list(map(int, ecg))
ppg = list(map(int, ppg))
acc_x = list(map(int, acc_x))
acc_y = list(map(int, acc_y))
acc_z = list(map(int, acc_z))

downsample = 2  # ---------------------- DOWNSAMPLING

ref_ecg = ref_ecg[::downsample]
ecg = ecg[::downsample]
ppg = ppg[::downsample]
acc_x = acc_x[::downsample]
acc_y = acc_y[::downsample]
acc_z = acc_z[::downsample]


for i in range(len(ref_ecg)):
    ref_ecg[i] = ref_ecg[i] / (2 ** 16) - 0.5
    ecg[i] = ecg[i] / (2 ** 16) - 0.5
    ppg[i] = ppg[i] / (2 ** 16) - 0.5
    acc_x[i] = acc_x[i] / (2 ** 16) - 0.5
    acc_y[i] = acc_y[i] / (2 ** 16) - 0.5
    acc_z[i] = acc_z[i] / (2 ** 16) - 0.5

#sos = signal.butter(2, 1, 'low', output='sos', fs=500)
sos = signal.butter(2, [0.6, 2], 'band', output='sos', fs=500)
filtered_ppg = signal.sosfilt(sos, ppg)

sos = signal.butter(2, [1, 15], 'band', output='sos', fs=500)
filtered_ecg = signal.sosfilt(sos, ecg)
filtered_ref_ecg = signal.sosfilt(sos, ref_ecg)

cutout = [0, None] if not args.l else [0, args.l]
#cutout = [1000, 10000]

if not args.f:
    x = np.arange(0, len(ppg[cutout[0]:cutout[1]])/30000*downsample, 1/30000*downsample)
    fig, axs = plt.subplots(3)
    axs[0].plot(x, ref_ecg[cutout[0]:cutout[1]], label="ref_ecg")
    axs[1].plot(x, ecg[cutout[0]:cutout[1]], label="ecg")
    axs[2].plot(x, ppg[cutout[0]:cutout[1]], label="ppg")
    axs[0].legend()
    axs[1].legend()
    axs[2].legend()
    axs[0].grid()
    axs[1].grid()
    axs[2].grid()
    plt.show()
else:
    x = np.arange(0, len(ppg[cutout[0]:cutout[1]]) / 30000, 1 / 30000)
    fig, axs = plt.subplots(3)
    axs[0].plot(x, filtered_ref_ecg[cutout[0]:cutout[1]], label="filtered_ref_ecg")
    axs[1].plot(x, filtered_ecg[cutout[0]:cutout[1]], label="filtered_ecg")
    axs[2].plot(x, filtered_ppg[cutout[0]:cutout[1]], label="filtered_ppg")
    axs[0].legend()
    axs[1].legend()
    axs[2].legend()
    axs[0].grid()
    axs[1].grid()
    axs[2].grid()
    plt.show()


x = np.arange(0, len(acc_x[cutout[0]:cutout[1]])/30000*downsample, 1/30000*downsample)
fig, axs = plt.subplots(3)
axs[0].plot(x, acc_x[cutout[0]:cutout[1]], label="acc_x")
axs[1].plot(x, acc_y[cutout[0]:cutout[1]], label="acc_y")
axs[2].plot(x, acc_z[cutout[0]:cutout[1]], label="acc_z")
axs[0].legend()
axs[1].legend()
axs[2].legend()
axs[0].grid()
axs[1].grid()
axs[2].grid()
plt.show()






#plt.plot(x, filtered_ppg, label="ppg")
#plt.legend()
#plt.xlabel("Sekunden [s]")
#plt.ylabel("ecg")
#plt.show()

#a = 0
#b = 6000
#c = 1
#while c < 12:
#    fft = np.fft.fft(y[a:b])
#    xfft = np.fft.fftfreq(len(fft), d=1/100)
#    fft_color = np.absolute(fft)
#    #peak_indices = signal.find_peaks(fft_color, height=10000, distance=100)
#    #print("Peaks:", len(peak_indices[0]))
#    print(c, " | respiration freq:", (np.argmax(fft_color[math.floor(60*0.1):math.floor(len(fft_color)/2)])+math.floor(60*0.1))/60, "Hz\n")
#    plt.plot(xfft, fft_color)
#    plt.xlabel("Frequenz [Hz]")
#    plt.ylabel("Amplitude")
#    plt.show()
#    a = a + 6000
#    b = b + 6000
#    c = c + 1
