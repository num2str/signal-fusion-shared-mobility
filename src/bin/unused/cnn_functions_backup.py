from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping
from tensorflow.keras.models import load_model, Model
from matplotlib import pyplot as plt
import os.path as path
import utils
import numpy as np


parent_dir = path.abspath(path.join("../.."))
batch_size = 30
epochs = 100


def train_model(model, x_train, y_train, x_valid, y_valid, r_type, model_name, k, fold):

    callbacks = [ReduceLROnPlateau(monitor='val_loss', mode='min', factor=0.01, patience=3),
                 ModelCheckpoint(filepath=f'{parent_dir}/out/train/{r_type}/{model_name}_K{k}_' +
                                          f'without_{fold}_weights.h5',
                                 monitor='val_loss', mode='min', save_best_only=True, save_weights_only=True),
                 EarlyStopping(monitor='val_loss', mode='min', verbose=1, patience=10)]

    # train the CNN
    history = model.fit(x_train, y_train,
                        batch_size=batch_size,
                        epochs=epochs,
                        verbose=1,
                        validation_data=(x_valid, y_valid),
                        callbacks=callbacks,
                        shuffle=True)

    return model, history


def predict(model, x_test):

    probabilities = model.predict(x=x_test)

    return probabilities


def load_cnn(r_type, model_name, ts, k):

    # load the best scoring trained CNN model based on min loss
    # print(f"{model_name}_K{k}_model")
    path_to_model = f'{parent_dir}/out/train/{r_type}/{model_name}_K{k}_without_{ts}_model.h5'
    restored_model = load_model(path_to_model)
    restored_model.load_weights(f'{parent_dir}/out/train/{r_type}/{model_name}_K{k}_without_{ts}_weights.h5')

    return restored_model


# ----- further functionalities below ----- #

def format_input_data(in_data, k, model_name, channels):

    # print(f"in_data shape: {in_data.shape}")

    if model_name != "chandra_basic":

        print("> Prepare individual k channels.")
        if k == 1:
            print(">> extracting ecg")
            x_ecg = [x[:, 0] for x in in_data]
            x_ecg = np.array(x_ecg)
            x_ecg = np.reshape(x_ecg, (x_ecg.shape[0], x_ecg.shape[1], 1))

            return x_ecg

        if k == 2:
            print(">> extracting ecg and ppg data.")
            x_ecg = [x[:, 0] for x in in_data]
            x_ecg = np.array(x_ecg)
            x_ecg = np.reshape(x_ecg, (x_ecg.shape[0], x_ecg.shape[1], 1))

            x_ppg = [x[:, 2] for x in in_data]
            x_ppg = np.array(x_ppg)
            x_ppg = np.reshape(x_ppg, (x_ppg.shape[0], x_ppg.shape[1], 1))

            # print(f"shape x_ecg: {x_ecg.shape}")
            # print(f"shape x_ppg: {x_ppg.shape}")
            return [x_ecg, x_ppg]

        elif k == 3:
            print(">> extracting ecg, ppg and ippg data.")
            x_ecg = [x[:, 0] for x in in_data]
            x_ecg = np.array(x_ecg)
            x_ecg = np.reshape(x_ecg, (x_ecg.shape[0], x_ecg.shape[1], 1))

            x_ppg = [x[:, 2] for x in in_data]
            x_ppg = np.array(x_ppg)
            x_ppg = np.reshape(x_ppg, (x_ppg.shape[0], x_ppg.shape[1], 1))

            x_ippg = [x[:, 3] for x in in_data]
            x_ippg = np.array(x_ippg)
            x_ippg = np.reshape(x_ippg, (x_ippg.shape[0], x_ippg.shape[1], 1))

            return [x_ecg, x_ppg, x_ippg]

        else:
            print(">> extract ecg, ppg, ippg and bcg data.")
            x_ecg = [x[:, 0] for x in in_data]
            x_ecg = np.array(x_ecg)
            x_ecg = np.reshape(x_ecg, (x_ecg.shape[0], x_ecg.shape[1], 1))

            x_ppg = [x[:, 2] for x in in_data]
            x_ppg = np.array(x_ppg)
            x_ppg = np.reshape(x_ppg, (x_ppg.shape[0], x_ppg.shape[1], 1))

            x_ippg = [x[:, 3] for x in in_data]
            x_ippg = np.array(x_ippg)
            x_ippg = np.reshape(x_ippg, (x_ippg.shape[0], x_ippg.shape[1], 1))

            x_bcg = [x[:, 1] for x in in_data]
            x_bcg = np.array(x_bcg)
            x_bcg = np.reshape(x_bcg, (x_bcg.shape[0], x_bcg.shape[1], 1))

            return [x_ecg, x_ppg, x_ippg, x_bcg]

    else:
        print("> Prepare combined k channels.")
        #channels = utils.signal_selection(k)
        channels = channels
        print("> extract data from selected channels.")
        x_train = [x[:, channels] for x in in_data]
        x_train = np.array(x_train)
        print(x_train.shape)
        return x_train


def plot_training(history, model_name):

    fig, (ax1, ax2) = plt.subplots(2)
    plt.subplots_adjust(hspace=0.35)
    ax1.set_title(f"Modell: {model_name} - Vergleich Verlust", fontweight="bold", fontsize=14)
    ax1.plot(history.history["loss"], 'xkcd:grey')
    ax1.plot(history.history["val_loss"], 'xkcd:crimson')
    ax1.set_ylabel("Verlust", fontsize=13)
    ax1.set_xlabel("Epochen", fontsize=13)
    ax1.set_ylim([0, max(history.history["val_loss"])])
    ax1.set_xlim([1, len(history.history["loss"])])
    ax1.legend(["Train", "Val"], loc="upper right")

    ax2.set_title(f"Modell: {model_name} - Vergleich Genauigkeit", fontweight="bold", fontsize=14)
    ax2.plot(history.history["binary_accuracy"], 'xkcd:grey')
    ax2.plot(history.history["val_binary_accuracy"], 'xkcd:crimson')
    ax2.set_ylabel("Genauigkeit", fontsize=13)
    ax2.set_xlabel("Epochen", fontsize=13)
    ax2.set_ylim([0, 1])
    ax2.set_xlim([1, len(history.history["binary_accuracy"])])
    ax2.legend(["Train", "Val"], loc="upper left")

    plt.show()


def visualize_feature_map(x, y, r_type, model_name, k):

    import numpy as np
    import matplotlib.gridspec as gridspec
    from res.bin import utils
    import random, wfdb
    from sklearn.preprocessing import minmax_scale

    plt.rcParams.update({'font.size': 12})

    y_zeros, x_zeros = [], []
    y_ones, x_ones = [], []

    for i in range(len(y)):
        if y[i] == 1:
            x_ones.append(x[i])
            y_ones.append(y[i])
        else:
            x_zeros.append(x[i])
            y_zeros.append(y[i])

    r1 = random.randint(0, len(x_ones) - 1)
    r0 = random.randint(0, len(x_zeros) - 1)

    rnd_0_seg = np.copy(x[r0])
    rnd_1_seg = np.copy(x[r1])

    # wfdb.plot_items(rnd_1_seg)

    x_r0_seg = np.reshape(rnd_0_seg, (1, rnd_0_seg.shape[0], rnd_0_seg.shape[1]))
    x_r1_seg = np.reshape(rnd_1_seg, (1, rnd_1_seg.shape[0], rnd_1_seg.shape[1]))

    # visualize feature map
    K = k + 1  # 1 for feature_map

    restored_model = load_cnn(r_type, model_name, k)
    conv_out_model = Model(inputs=restored_model.inputs, outputs=restored_model.layers[3].output)
    conv_out_model.summary()

    _, seg_r0_features = predict(model=conv_out_model, x_test=x_r0_seg)
    _, seg_r1_features = predict(model=conv_out_model, x_test=x_r1_seg)

    # get fourier transformation
    fourier_seg, freq_seg = utils.fft(x_r1_seg)
    fourier_feat, freq_feat = utils.fft(seg_r1_features)

    fig = plt.figure()
    gs = fig.add_gridspec(2, 2, hspace=0, wspace=0)
    (ax1, ax2), (ax3, ax4) = gs.subplots(sharex='col', sharey='row')

    ax1.plot(minmax_scale(rnd_1_seg[:, 0], feature_range=(-1, 1)), 'xkcd:navy')
    ax2.plot(freq_seg[1:], minmax_scale(fourier_seg[1:], feature_range=(-1, 1)), 'xkcd:navy')
    ax3.plot(minmax_scale(seg_r1_features[0], feature_range=(-1, 1)), 'xkcd:navy')
    ax4.plot(freq_feat[1:], minmax_scale(fourier_feat[1:], feature_range=(-1, 1)), 'xkcd:navy')

    plt.show()

    """
    positions = range(1, K + 1)

    # plt.subplots_adjust(0.05, 0.06, 0.98, 0.96, None, 0.35)
    fig = plt.figure(1)
    for i in range(K):
        ax = fig.add_subplot(K, 1, positions[i])
        if i == K - 1:
            ax.plot(minmax_scale(seg_r1_features[0], feature_range=(-1, 1)), 'xkcd:navy')
        else:
            ax.plot(minmax_scale(rnd_1_seg[:, 0], feature_range=(-1, 1)), 'xkcd:navy')

        # ax.set_title(f"Proband #{subjects[k]}, Signal: {signal.upper()} - {trans}", fontweight="bold", fontsize=16)

    plt.show()
    
    # get fourier transformation
    fourier_seg, freq_seg = utils.fft(x_r1_seg)
    fourier_feat, freq_feat = utils.fft(seg_r1_features)

    fig, (ax1, ax2) = plt.subplots(2)

    trans = "lenkend" if r_type == "motion" else "ruhig sitzend"

    ax1.set_title(f"Signal: EKG - {trans}", fontweight="bold", fontsize=14)
    ax1.plot(freq_seg[1:], minmax_scale(fourier_seg[1:], feature_range=(-1, 1)), 'xkcd:navy')
    ax1.set_xlabel('Frequenz [Hz]', fontsize=13)
    ax1.set_ylabel('Amplitude [μV]', fontsize=13)

    ax2.set_title(f"Signal: EKG - {trans}", fontweight="bold", fontsize=14)
    ax2.plot(freq_feat[1:], minmax_scale(fourier_feat[1:], feature_range=(-1, 1)), 'xkcd:navy')
    ax2.set_xlabel('Frequenz [Hz]', fontsize=13)
    ax2.set_ylabel('Amplitude [μV]', fontsize=13)

    plt.show()
    """
