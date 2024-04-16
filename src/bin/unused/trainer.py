import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, StratifiedShuffleSplit, LeaveOneOut
from datetime import date
from timeit import default_timer as timer
import tensorflow.keras.backend as K
import os.path as path

import tensorflow.compat.v1 as tfc
import tensorflow as tf

# import models and general CNN functions
from res.bin import cnn_functions
from res.model import model_basic, model_sbsf, model_kbsf, model_vf, model_kf

# clear session before calling TensorBoard
K.clear_session()

# tf.config.threading.set_intra_op_parallelism_threads(4)

seed = 2302  # set seed number for reproduction
np.random.seed(seed)
tf.random.set_seed(seed)
tfc.set_random_seed(seed)

# ADJUSTABLE VARIABLES
skf = StratifiedKFold(n_splits=10, random_state=seed, shuffle=True)  # declare cross validation function
kf = KFold(n_splits=10, random_state=seed, shuffle=True)

record_type = "motion"  # pick record type; e.g. "rest" or "motion"
model = model_kbsf  # pick whatever model should be trained; make sure its imported before
plotting = 0  # 1: plot training results, 0: no plotting
_NO = 2  # set number of channels/signals ==> default/max value is 4

"""
# PATH VARIABLES
PARENT_DIR = path.abspath(path.join("../.."))
PATH_TO_TRAIN = f'{PARENT_DIR}/data/preprocessed/train/{record_type}/'
PATH_TO_MODELS = f'../model/'
"""

# PATH VARIABLES
PARENT_DIR = path.abspath(path.join("../.."))
PATH_TO_TEST = f'{PARENT_DIR}/data/preprocessed/test/{record_type}/'

# per-fold container for scoring
all_val_loss, all_val_acc = [], []
all_val_loss2, all_val_acc2 = [], []
all_val_loss3, all_val_acc3 = [], []
all_val_loss4, all_val_acc4 = [], []


def cross_validate(data, label):

    import wfdb

    print(len(data))  # should be 12

    # determine no of signals
    # no_sig = data.shape[2]
    print(f"NO SIGNALS: {_NO}")
    # print(f"NO SEGMENTS: {data.shape[0]}")

    fold_no = 0

    # load initial untrained neural net
    init_model = model.create(_NO)

    #print(data.shape)
    # implementing k-fold cross training
    print("> train model [~]")
    # for train_index, test_index in kf.split(data, label):

    assert len(data) == len(label)

    for i in range(len(data) - 1):

        test_data = data[i]


        print(train_index)
        # split train and validation data
        x_train, x_valid = data[train_index], data[test_index]
        y_train, y_valid = label[train_index], label[test_index]

        # select channels to train on
        if _NO:
            x_train = cnn_functions.format_input_data(x_train, _NO, model.MODEL_NAME)
            x_valid = cnn_functions.format_input_data(x_valid, _NO, model.MODEL_NAME)

        # initial_weights = init_model.get_weights()
        if fold_no == 0:
            init_model.summary()

        """
        # for testing (comment ouf if not needed)
        print(len(x_train))
        print(x_train[0][0])
        print(len(x_train[0][0]))
        wfdb.plot_items(x_train[2][0])
        break
        """
        
        # train model
        fit_model, history = cnn_functions.train_model(init_model, x_train, y_train, x_valid, y_valid, record_type,
                                                       model.MODEL_NAME, _NO, fold_no)

        # evaluation of the trained model with respect to max accuracy and min loss
        val_loss, val_acc = fit_model.evaluate(x_valid, y_valid, verbose=0)

        # loss, val_loss, val_loss2, val_loss3, val_loss4, val_acc, val_acc2, val_acc3, val_acc4 = fit_model.evaluate(x_valid, y_valid, verbose=0)  # vf k=2

        # loss, val_loss, val_loss2, val_acc, val_acc2 = fit_model.evaluate(
        #        x_valid, y_valid, verbose=0)

        all_val_acc.append(val_acc)
        all_val_loss.append(val_loss)

        # all_val_acc2.append(val_acc2)
        # all_val_loss2.append(val_loss2)
        """
        all_val_acc3.append(val_acc3)
        all_val_loss3.append(val_loss3)

        all_val_acc4.append(val_acc4)
        all_val_loss4.append(val_loss4)
        """

        print(f"> Completed fold #{fold_no + 1}\n"
              f"> Accuracy on validation data: {val_acc} - Loss on validation data: {val_loss} || ")
              # f"Accuracy k2 on validation data: {val_acc2} - Loss k2 on validation data: {val_loss2} || ")
              # f"Accuracy k3 on validation data: {val_acc3} - Loss k3 on validation data: {val_loss3} || "
              # f"Accuracy k4 on validation data: {val_acc4} - Loss k4 on validation data: {val_loss4} || ")

        # save model
        fit_model.save(f'{PARENT_DIR}/out/train/{record_type}/{model.MODEL_NAME}_K{_NO}_Fold{fold_no}_model.h5')
        print("> Saved model and weights.")

        # plotting
        if plotting:
            cnn_functions.plot_training(history, model.MODEL_NAME)

        fold_no += 1


def evaluation_report(run_time, k):
    log_file = f'{PARENT_DIR}/out/train/{record_type}/{model.MODEL_NAME}_K{k}_{date.today()}_log.txt'
    with open(log_file, "w") as log:
        log.write(f"\nDate: {date.today()}")
        log.write('\n\nScore per fold:')
        for i in range(0, len(all_val_acc)):
            # log.write(f'\n> Fold {i + 1} - Accuracy: {all_val_acc[i]} - Loss: {all_val_loss[i]}')
            log.write(f'\n> Fold {i + 1} - Accuracy: {all_val_acc[i]} - Loss: {all_val_loss[i]} || ')
                      # f'Accuracy K2: {all_val_acc2[i]} - Loss K2: {all_val_loss2[i]} || ')
                      # f'Accuracy K3: {all_val_acc3[i]} - Loss K3: {all_val_loss3[i]} || '
                      # f'Accuracy K4: {all_val_acc4[i]} - Loss K4: {all_val_loss4[i]} || ')

        log.write(f'\n\nAverage scores: - Accuracy: {np.mean(all_val_acc)} - Loss: {np.mean(all_val_loss)}')
        log.write(f"\n\nrun time: {run_time}")


def run():

    from res.bin import utils
    import wfdb, glob, re

    t_start = timer()

    """
    # load training data and labels
    x = np.load(PATH_TO_TRAIN + "train_x.npy")
    y = np.load(PATH_TO_TRAIN + "train_y.npy")
    print("> data loaded.")
        
    
    # select channels to train on
    if _NO < 4:
        x_train = cnn_functions.format_input_data(x, _NO, model.MODEL_NAME)
    else:
        print("> use default train data.")
        x_train = np.copy(x)
    """

    # load training data and labels
    all_test_x = sorted(glob.glob(PATH_TO_TEST + "*x.npy"))
    all_test_y = sorted(glob.glob(PATH_TO_TEST + "*y.npy"))

    global snippets, labels

    snippets = []
    labels = []

    for i in range(len(all_test_x)):

        x_data = all_test_x[i]
        x = np.load(x_data)
        snippets.append(x)
        y_data = all_test_y[i]
        y = np.load(y_data)
        labels.append(y)
        print(f"processed {i}")
        # x_name = re.findall(r'[+-]?\d+', x_data)[0]
        # y_name = re.findall(r'[+-]?\d+', y_data)[0]


    # train model and weights in k-fold cross validation
    cross_validate(snippets, labels)
    print("> train model [x]")

    # log process time
    t_end = timer()
    t_delta = t_end - t_start
    print(f"> run time: {t_delta}")

    # generate evaluation log
    evaluation_report(t_delta, _NO)


if __name__ == "__main__":
    run()
