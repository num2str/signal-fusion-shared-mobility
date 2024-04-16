import time
import numpy as np
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    StratifiedShuffleSplit,
    LeaveOneOut,
)
from datetime import date
from timeit import default_timer as timer
import tensorflow.keras.backend as K
import os.path as path

import tensorflow.compat.v1 as tfc
import tensorflow as tf

import importlib.util

spec = importlib.util.spec_from_file_location(
    "model", "/work/y0088166/Project/redundant-system-car-work/src/model/model_basic.py"
)
model_dir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_dir)
model_dir.__package__

spec1 = importlib.util.spec_from_file_location(
    "model", "/work/y0088166/Project/redundant-system-car-work/src/model/model_sbsf.py"
)
model_dir1 = importlib.util.module_from_spec(spec1)
spec1.loader.exec_module(model_dir1)
model_dir1.__package__

spec2 = importlib.util.spec_from_file_location(
    "model", "/work/y0088166/Project/redundant-system-car-work/src/model/model_kbsf.py"
)
model_dir2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(model_dir2)
model_dir2.__package__

MODEL_DIRS = [model_dir, model_dir1, model_dir2] ## 

import cnn_functions

seed = 2302  # set seed number for reproduction
np.random.seed(seed)
tf.random.set_seed(seed)
tfc.set_random_seed(seed)

# ADJUSTABLE VARIABLES

EXCLUDED_DATA_SET_NO = None

skf = StratifiedKFold(
    n_splits=10, random_state=seed, shuffle=True
)  # declare cross validation function
kf = KFold(n_splits=10, random_state=seed, shuffle=True)

record_type = "motion"  # pick record type; e.g. "rest" or "motion"
model = None
plotting = 0  # 1: plot training results, 0: no plotting
_NO = None  # set number of channels/signals ==> default/max value is 4


# PATH VARIABLES
PARENT_DIR = path.abspath(path.join("../.."))
PATH_TO_TRAIN = f"{PARENT_DIR}/data/preprocessed/train/{record_type}/"

# per-fold container for scoring
all_val_loss, all_val_acc = [], []


def cross_validate(data, label, channels):
    print(f"NO SIGNALS USED: {_NO}")

    # load initial untrained neural net
    init_model = model.create(_NO)

    assert len(data) == len(label)

    print("start LOOCV training")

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

    print("> train model [~]")
    # train model
    fit_model, history = cnn_functions.train_model(
        init_model,
        x_train,
        y_train,
        x_valid,
        y_valid,
        record_type,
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
        f"> Completed training..\n"
        f"> Accuracy on validation data: {val_acc} - Loss on validation data: {val_loss} || "
    )

    # save model
    channels_representation = "-".join(str(channel) for channel in channels)
    model_savepoint = f"{PARENT_DIR}/out/train/{record_type}/{model.MODEL_NAME}_K{_NO}_{channels_representation}_without_{EXCLUDED_DATA_SET_NO}_model.h5"
    print(f"[LOG][CROSS_VALIDATE]: saving model: {model_savepoint}")
    print(model_savepoint)
    try:
        fit_model.save(model_savepoint)
        print("[LOG][CROSS_VALIDATE]: Saved model and weights")
    except OSError as ose:
        print("[LOG][CROSS_VALIDATE]: Got OSError while saving")
    except ValueError:
        print(ValueError)

    # plotting
    if plotting:
        cnn_functions.plot_training(history, model.MODEL_NAME)


# ? needed?
def evaluation_report(run_time, k):
    log_file = f"{PARENT_DIR}/out/train/{record_type}/{model.MODEL_NAME}_K{k}_{date.today()}_log.txt"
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


def run(channels):
    t_start = timer()
    K.clear_session()

    # load training data and labels
    x = np.load(PATH_TO_TRAIN + f"train_x_without_{EXCLUDED_DATA_SET_NO}.npy")
    y = np.load(PATH_TO_TRAIN + f"train_y_without_{EXCLUDED_DATA_SET_NO}.npy")
    print("> data loaded.")

    # train model and weights in k-fold cross validation
    cross_validate(x, y, channels)
    print("> trained model [x]")

    # log process time
    t_end = timer()
    t_delta = t_end - t_start
    print(f"> run time: {t_delta}")

    # generate evaluation log
    evaluation_report(t_delta, _NO)


def csv_log_update(model_number, channels, excluded):
    import pandas as pd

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
        "/work/y0088163/Project/redundant-system-car-work/src/bin/log_training_progress.csv",
        mode="a",
        index=False,
        header=False,
        sep=";",
    )

def get_last_training():
    import json
    import pandas as pd

    try:

        df = pd.read_csv(
            "/work/y0088163/Project/redundant-system-car-work/src/bin/log_training_progress.csv",
            delimiter=";",
        )

        model_number = df.loc[df.last_valid_index(), "model_number"]
        channels = json.loads(df.loc[df.last_valid_index(), "channels"])
        excluded = df.loc[df.last_valid_index(), "excluded"]

        return (model_number, channels, excluded)

    except Exception as e:
        print("LOG:GET_LAST_TRAINING: Exception occourd: " + str(e))
        return (None, None, None)


def main():
    import config

    global EXCLUDED_DATA_SET_NO
    global model
    global _NO

    last_model_number, last_channels, last_excluded = get_last_training()
    print(f"LOG:MAIN: Last model number: {last_model_number}")
    print(f"LOG:MAIN: Last channels: {last_channels}")
    print(f"LOG:MAIN: Last excluded: {last_excluded}")

    excluded_dataset_numbers = (
        config.EXCLUDED_DATASET_NUMBERS_CITY
        + config.EXCLUDED_DATASET_NUMBERS_RURAL
        + config.EXCLUDED_DATASET_NUMBERS_HIGHWAY
    )
    #excluded_dataset_numbers.remove(None)  # I know that is shitty
    #excluded_dataset_numbers.remove(None)
    #excluded_dataset_numbers.remove(None)

    if last_model_number is not None and last_channels is not None and last_excluded is not None:
        start_model_index = last_model_number
        start_channels_index = config.CHANNEL_PERMUTATIONS.index(last_channels)
        start_excluded_index = excluded_dataset_numbers.index(last_excluded) + 1
    else:
        print(f"LOG:MAIN: First training. Resetting all starting points.")
        start_model_index = 0
        start_channels_index = 0
        start_excluded_index = 0
    print("============================================================")
    print(f"LOG:MAIN: STARTING TRAININGS with {start_model_index};{start_channels_index};{start_excluded_index}")
    print("============================================================")


    for model in MODEL_DIRS[start_model_index:]:
        print(f"LOG:MAIN:INFO: {model.MODEL_NAME}")

        for channels in config.CHANNEL_PERMUTATIONS[start_channels_index:]:
            print(f"LOG:MAIN:INFO: Channels={channels}")
            _NO = len(channels)

            for EXCLUDED_DATA_SET_NO in excluded_dataset_numbers[start_excluded_index:]:
                print(f"LOG:MAIN:INFO: Excluded number: {EXCLUDED_DATA_SET_NO}")
                print(f"LOG:MAIN: Run model ({model}) with channels {channels} (#{_NO}) and excluded {EXCLUDED_DATA_SET_NO}\n")
                
                #if EXCLUDED_DATA_SET_NO == 8:
                #    print(
                #        f"LOG:MAIN: Skipping model_index:{channels}:{EXCLUDED_DATA_SET_NO} because train_x_without_{EXCLUDED_DATA_SET_NO}.npy does not exist."
                #    )
                #    continue

                # Now run
                run(channels)
                print(
                    f"LOG:MAIN: writing to csv model_index;{channels};{EXCLUDED_DATA_SET_NO}"
                )

                csv_log_update(MODEL_DIRS.index(model), channels, EXCLUDED_DATA_SET_NO)
                
            start_excluded_index = 0

        start_channels_index = 0


    print("LOG:MAIN:INFO: All done.")


if __name__ == "__main__":
    main()
