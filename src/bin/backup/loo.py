import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, StratifiedShuffleSplit, LeaveOneOut
from datetime import date
from timeit import default_timer as timer
import tensorflow.keras.backend as K
import os.path as path

import tensorflow.compat.v1 as tfc
import tensorflow as tf

import importlib.util
spec = importlib.util.spec_from_file_location("model", "/work/joawarne/Project/redundant-system-car-work/src/model/model_basic.py")
model_dir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_dir) 
model_dir.__package__

spec1 = importlib.util.spec_from_file_location("model", "/work/joawarne/Project/redundant-system-car-work/src/model/model_sbsf.py")
model_dir1 = importlib.util.module_from_spec(spec1)
spec1.loader.exec_module(model_dir1) 
model_dir1.__package__

spec2 = importlib.util.spec_from_file_location("model", "/work/joawarne/Project/redundant-system-car-work/src/model/model_kbsf.py")
model_dir2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(model_dir2) 
model_dir2.__package__

import cnn_functions 

# clear session before calling TensorBoard
K.clear_session()

# tf.config.threading.set_intra_op_parallelism_threads(4)

seed = 2302  # set seed number for reproduction
np.random.seed(seed)
tf.random.set_seed(seed)
tfc.set_random_seed(seed)

# ADJUSTABLE VARIABLES

EXCLUDED_DATA_SET_NO = 12 # IMPORTANT! Which data set is used

skf = StratifiedKFold(n_splits=10, random_state=seed, shuffle=True)  # declare cross validation function
kf = KFold(n_splits=10, random_state=seed, shuffle=True)

record_type = "motion"  # pick record type; e.g. "rest" or "motion"
model =  model_dir2 # pick whatever model should be trained; make sure its imported before
print(model)
print(type(model))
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
PATH_TO_TRAIN = f'{PARENT_DIR}/data/preprocessed/train/{record_type}/'

# per-fold container for scoring
all_val_loss, all_val_acc = [], []


def cross_validate(data, label):
    """
    no_splits = len(data)
    x_all = np.zeros(shape=(1, 251, 4), dtype=np.float64)
    y_all = np.zeros(shape=(1, 1), dtype=np.float64)

    assert len(data) == 12  # since there are twelve subjects
    assert len(data) == len(label)
    """
    print(f"NO SIGNALS USED: {_NO}")

    # load initial untrained neural net
    init_model = model.create(_NO)

    assert len(data) == len(label)

    """
    print("prepare data for LOOCV.")
    # manually prepare data for LOOCV
    for i in range(len(data) - 1):

        
        test_x = data[i]
        test_y = label[i]

        # print(len(test_x))

        np.save(f'{PARENT_DIR}/data/preprocessed/test/{record_type}/test_{i}_x.npy', test_x)
        np.save(f'{PARENT_DIR}/data/preprocessed/test/{record_type}/test_{i}_y.npy', test_y)
        

        data.pop(i)
        train_x = data
        label.pop(i)
        train_y = label

        print(f"testing on {i+1} data set and stacking the rest on to training staple..")
        for j in range(len(train_x) - 1):

            x_all = np.append(x_all, train_x[j], axis=0)
            y_all = np.append(y_all, train_y[j], axis=0)
            if j == 2:
                print(f"x_all shape: {x_all.shape}")
                break
    """
    print("start LOOCV training")

    # split train and validation data
    x_train, x_valid, y_train, y_valid = train_test_split(data, label, test_size=0.20, random_state=42,
                                                          shuffle=False)

    # select channels to train on
    if _NO:
        x_train = cnn_functions.format_input_data(x_train, _NO, model.MODEL_NAME)
        x_valid = cnn_functions.format_input_data(x_valid, _NO, model.MODEL_NAME)

    # initial_weights = init_model.get_weights()
    # if i == 0:
    init_model.summary()

    print("> train model [~]")
    # train model
    fit_model, history = cnn_functions.train_model(init_model, x_train, y_train, x_valid, y_valid, record_type,
                                                   model.MODEL_NAME, _NO, EXCLUDED_DATA_SET_NO)

    # evaluation of the trained model with respect to max accuracy and min loss
    val_loss, val_acc = fit_model.evaluate(x_valid, y_valid, verbose=0)

    all_val_acc.append(val_acc)
    all_val_loss.append(val_loss)

    print(f"> Completed training..\n"
          f"> Accuracy on validation data: {val_acc} - Loss on validation data: {val_loss} || ")

    # save model
    fit_model.save(f'{PARENT_DIR}/out/train/{record_type}/{model.MODEL_NAME}_K{_NO}_' +
                   f'without_{EXCLUDED_DATA_SET_NO}_model.h5')
    print("> Saved model and weights.")

    # plotting
    if plotting:
        cnn_functions.plot_training(history, model.MODEL_NAME)


def evaluation_report(run_time, k):
    log_file = f'{PARENT_DIR}/out/train/{record_type}/{model.MODEL_NAME}_K{k}_{date.today()}_log.txt'
    with open(log_file, "w") as log:
        log.write(f"\nDate: {date.today()}")
        log.write('\n\nScore per fold:')
        for i in range(0, len(all_val_acc)):
            log.write(f'\n> Fold {i + 1} - Accuracy: {all_val_acc[i]} - Loss: {all_val_loss[i]} || ')

        log.write(f'\n\nAverage scores: - Accuracy: {np.mean(all_val_acc)} - Loss: {np.mean(all_val_loss)}')
        log.write(f"\n\nrun time: {run_time}")


def run():

    import utils
    import wfdb, glob, re

    t_start = timer()

    # load training data and labels
    x = np.load(PATH_TO_TRAIN + f"train_x_without_{EXCLUDED_DATA_SET_NO}.npy")
    y = np.load(PATH_TO_TRAIN + f"train_y_without_{EXCLUDED_DATA_SET_NO}.npy")
    print("> data loaded.")
        
    """
    # select channels to train on
    if _NO < 4:
        x_train = cnn_functions.format_input_data(x, _NO, model.MODEL_NAME)
    else:
        print("> use default train data.")
        x_train = np.copy(x)


    # load training data and labels
    all_x = sorted(glob.glob(PATH_TO_TRAIN + "*x.npy"))
    all_y = sorted(glob.glob(PATH_TO_TRAIN + "*y.npy"))

    X = []
    Y = []

    for i in range(len(all_x)):

        x_data = all_x[i]
        x_name = re.findall(r'[+-]?\d+', x_data)[0]
        x = np.load(x_data)
        X.append(x)
        y_data = all_y[i]
        y = np.load(y_data)
        Y.append(y)

        print(f"processed {x_name}")
        # y_name = re.findall(r'[+-]?\d+', y_data)[0]
    """
    # train model and weights in k-fold cross validation
    cross_validate(x, y)
    print("> train model [x]")

    # log process time
    t_end = timer()
    t_delta = t_end - t_start
    print(f"> run time: {t_delta}")

    # generate evaluation log
    evaluation_report(t_delta, _NO)


if __name__ == "__main__":
    run()
