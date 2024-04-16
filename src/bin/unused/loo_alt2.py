import time
from datetime import date
from timeit import default_timer as timer
import numpy as np
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    StratifiedShuffleSplit,
    LeaveOneOut,
)
import tensorflow.keras.backend as K
import tensorflow.compat.v1 as tfc
import tensorflow as tf
import importlib.util

import os.path as path
import json
import pandas as pd
import shutil

import config
import cnn_functions


#np.random.seed(config.SEED)
#tf.random.set_seed(config.SEED)
#tfc.set_random_seed(config.SEED)

# global variables
EXCLUDED_DATA_SET_NO = None
_NO = None  # set number of channels/signals ==> default/max value is 4
all_val_loss, all_val_acc = [], []  # per-fold container for scoring


def import_models():
    spec = importlib.util.spec_from_file_location(
        "model", config.MODEL_BASIC
    )
    model_dir = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_dir)
    model_dir.__package__

    spec1 = importlib.util.spec_from_file_location(
        "model", config.MODEL_SBSF
    )
    model_dir1 = importlib.util.module_from_spec(spec1)
    spec1.loader.exec_module(model_dir1)
    model_dir1.__package__

    spec2 = importlib.util.spec_from_file_location(
        "model", config.MODEL_KBSF
    )
    model_dir2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(model_dir2)
    model_dir2.__package__

    return [model_dir, model_dir1, model_dir2]


def cross_validate(model, data, label, channels):
    #session = tf.Session()
    #tf.compat.v1.keras.backend.set_session(session)

    print(f"LOG:CROSS_VALIDATE: NO SIGNALS USED: {_NO}")

    # load initial untrained neural net
    init_model = model.create(_NO)

    assert len(data) == len(label)

    print("LOG:CROSS_VALIDATE: start LOOCV training")

    # split train and validation data
    x_train, x_valid, y_train, y_valid = train_test_split(
        data, label, test_size=0.20, random_state=42, shuffle=False
    )

    # select channels to train on
    if _NO:
        x_train = cnn_functions.format_input_data(
            x_train, _NO, model.MODEL_NAME, channels
        )
        x_valid = cnn_functions.format_input_data(
            x_valid, _NO, model.MODEL_NAME, channels
        )

    init_model.summary()

    print("LOG:CROSS_VALIDATE: > train model [~]")
    # train model
    fit_model, history = cnn_functions.train_model(
        init_model,
        x_train,
        y_train,
        x_valid,
        y_valid,
        model.MODEL_NAME,
        _NO,
        EXCLUDED_DATA_SET_NO,
        channels,
    )

    # evaluation of the trained model with respect to max accuracy and min loss
    val_loss, val_acc = fit_model.evaluate(x_valid, y_valid, verbose=1)

    all_val_acc.append(val_acc)
    all_val_loss.append(val_loss)

    print(
        f"LOG:CROSS_VALIDATE: > Completed training..\n"
        f"LOG:CROSS_VALIDATE: > Accuracy on validation data: {val_acc} - Loss on validation data: {val_loss} || "
    )

    # save model
    channels_representation = "-".join(str(channel) for channel in channels)
    #model_savepoint = f"{config.PARENT_DIR}/out/train/{model.MODEL_NAME}_K{_NO}_{channels_representation}_without_{EXCLUDED_DATA_SET_NO}_model.h5"
    model_savepoint = f"{config.PARENT_DIR}/out/train/{model.MODEL_NAME}_K{_NO}_{channels_representation}_without_{EXCLUDED_DATA_SET_NO}_model"
    print(f"[LOG][CROSS_VALIDATE]: saving model: {model_savepoint}")
    #try:
    #    fit_model.save(model_savepoint)
    #    print("[LOG][CROSS_VALIDATE]: Saved model and weights")
    #except OSError as ose:
    #    print("[LOG][CROSS_VALIDATE]: Got OSError while saving")
    #except ValueError:
    #    print(ValueError)
    fit_model.save(model_savepoint)
    print("[LOG][CROSS_VALIDATE]: Saved model and weights")

    # plotting
    if config.IS_PLOTTING:
        cnn_functions.plot_training(history, model.MODEL_NAME)

    del fit_model


# ? needed?
def evaluation_report(model, run_time, k):
    log_file = f"{config.PARENT_DIR}/out/train/{model.MODEL_NAME}_K{k}_{date.today()}_log.txt"
    with open(log_file, "w") as log:
        log.write(f"\nDate: {date.today()}")
        log.write("\n\nScore per fold:")
        for i in range(0, len(all_val_acc)):
            log.write(
                f"\n> Fold {i + 1} - Accuracy: {all_val_acc[i]} - Loss: {all_val_loss[i]} || "
            )

        log.write(
            f"\n\nAverage scores: - Accuracy: {np.mean(all_val_acc)} - Loss: {np.mean(all_val_loss)}"
        )
        log.write(f"\n\nrun time: {run_time}")


def run(model, channels):
    t_start = timer()

    # load training data and labels
    x = np.load(config.PATH_TO_TRAIN + f"train_x_without_{EXCLUDED_DATA_SET_NO}.npy")
    y = np.load(config.PATH_TO_TRAIN + f"train_y_without_{EXCLUDED_DATA_SET_NO}.npy")
    print("LOG:RUN: > data loaded.")

    # train model and weights in k-fold cross validation
    cross_validate(model, x, y, channels)
    print("LOG:RUN: > trained model [x]")

    # log process time
    t_end = timer()
    t_delta = t_end - t_start
    print(f"LOG:RUN: > run time: {t_delta}")

    # generate evaluation log
    evaluation_report(model, t_delta, _NO)

    K.clear_session()
    tf.compat.v1.reset_default_graph()
    np.random.seed(config.SEED)
    if tf.__version__[0] == '2':
        tf.random.set_seed(3)
    else:
        tf.set_random_seed(3)
    tfc.set_random_seed(config.SEED)


def csv_log_update(model_number, channels, excluded):

    df = pd.DataFrame(
        [
            {
                "model_number": model_number,
                "channels": str(channels),
                "excluded": excluded,
            }
        ]
    )
    df.to_csv(
        "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/bin/log_training_progress.csv",
        mode="a",
        index=False,
        header=False,
        sep=";",
    )


def get_last_training():

    try:

        df = pd.read_csv(
            "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/bin/log_training_progress.csv",
            delimiter=";",
        )

        model_number = df.loc[df.last_valid_index(), "model_number"]
        channels = json.loads(df.loc[df.last_valid_index(), "channels"])
        excluded = df.loc[df.last_valid_index(), "excluded"]

        return model_number, channels, excluded

    except Exception as e:
        print("LOG:GET_LAST_TRAINING: Exception occourd: " + str(e))
        return None, None, None


def main():

    global EXCLUDED_DATA_SET_NO
    global _NO

    last_model_number, last_channels, last_excluded = get_last_training()
    print(f"LOG:MAIN: Last model number: {last_model_number}")
    print(f"LOG:MAIN: Last channels: {last_channels}")
    print(f"LOG:MAIN: Last excluded: {last_excluded}")

    included_dataset_numbers = (
            config.EXCLUDED_DATASET
    )

    if last_model_number is not None and last_channels is not None and last_excluded is not None:
        start_model_index = last_model_number
        start_channels_index = config.CHANNEL_PERMUTATIONS.index(last_channels)
        start_included_index = included_dataset_numbers.index(last_excluded) + 1
    else:
        print(f"LOG:MAIN: First training. Resetting all starting points.")
        start_model_index = 0
        start_channels_index = 0
        start_included_index = 0

    model_dir = import_models()

    print("============================================================")
    print(f"LOG:MAIN: STARTING TRAININGS with {start_model_index};{start_channels_index};{start_included_index}")
    print("============================================================")

    print("LOG:MAIN: saving config.py to train folder for backup")
    shutil.copy("config.py", f"{config.PARENT_DIR}/{config.TRAINED_MODEL_PATH}/train_config_save.py")

    for model in model_dir[start_model_index:]:
        print(f"LOG:MAIN:INFO: {model.MODEL_NAME}")

        for channels in config.CHANNEL_PERMUTATIONS[start_channels_index:]:
            print(f"LOG:MAIN:INFO: Channels={channels}")
            _NO = len(channels)

            for EXCLUDED_DATA_SET_NO in included_dataset_numbers[start_included_index:]:
                print(f"LOG:MAIN:INFO: Excluded number: {EXCLUDED_DATA_SET_NO}")
                print(
                    f"LOG:MAIN: Run model ({model}) with channels {channels} (#{_NO}) and excluded {EXCLUDED_DATA_SET_NO}\n")

                # Now run
                run(model, channels)
                print(
                    f"LOG:MAIN: writing to csv model_index;{channels};{EXCLUDED_DATA_SET_NO}"
                )

                csv_log_update(model_dir.index(model), channels, EXCLUDED_DATA_SET_NO)

            start_included_index = 0

        start_channels_index = 0

    print("LOG:MAIN:INFO: All done.")


if __name__ == "__main__":
    #graph = tf.Graph()  # -------- TEST
    #with graph.as_default():
    #    session = tf.compat.v1.Session(graph=graph)
    #    with session.as_default():  # -------- TEST
    main()
