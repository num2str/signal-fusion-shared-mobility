import sys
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
import tensorflow.compat.v1 as tfc
import tensorflow as tf
import importlib.util
import argparse
import os

import config
import cnn_functions


np.random.seed(config.SEED)
tf.random.set_seed(config.SEED)
tfc.set_random_seed(config.SEED)

# global variables
all_val_loss, all_val_acc = [], []  # per-fold container for scoring


def import_models(model_num):
    if model_num == 0:
        spec = importlib.util.spec_from_file_location(
            "model", config.MODEL_BASIC
        )

    elif model_num == 1:
        spec = importlib.util.spec_from_file_location(
            "model", config.MODEL_SBSF
        )

    else:
        spec = importlib.util.spec_from_file_location(
            "model", config.MODEL_KBSF
        )

    model_dir = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_dir)
    model_dir.__package__

    return model_dir


def cross_validate(model, data, label, channels, data_set_no):

    print(f"LOG:CROSS_VALIDATE: NO SIGNALS USED: {len(channels)}")

    # load initial untrained neural net
    init_model = model.create(len(channels))

    assert len(data) == len(label)

    print("LOG:CROSS_VALIDATE: start LOOCV training")

    # split train and validation data
    x_train, x_valid, y_train, y_valid = train_test_split(
        data, label, test_size=0.20, random_state=42, shuffle=False
    )

    # select channels to train on
    if len(channels):
        x_train = cnn_functions.format_input_data(
            x_train, len(channels), model.MODEL_NAME, channels
        )
        x_valid = cnn_functions.format_input_data(
            x_valid, len(channels), model.MODEL_NAME, channels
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
        len(channels),
        data_set_no,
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
    #model_savepoint = f"{config.PARENT_DIR}/out/train/{model.MODEL_NAME}_K{len(channels)}_{channels_representation}_without_{data_set_no}_model.h5"
    model_savepoint = f"{config.MODEL_SAVE_DIR}{model.MODEL_NAME}_K{len(channels)}_{channels_representation}_without_{data_set_no}_model"
    print(f"[LOG][CROSS_VALIDATE]: saving model: {model_savepoint}")

    if not os.path.exists(config.MODEL_SAVE_DIR):
        os.makedirs(config.MODEL_SAVE_DIR)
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


# ? needed?
def evaluation_report(model, run_time, k):
    log_file = f"{config.MODEL_SAVE_DIR}{model.MODEL_NAME}_K{k}_{date.today()}_log.txt"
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


def main(model_num, channels, data_set_no):
    t_start = timer()

    model = import_models(model_num)

    # load training data and labels
    x = np.load(config.PATH_TO_TRAIN + f"train_x_without_{data_set_no}.npy")
    y = np.load(config.PATH_TO_TRAIN + f"train_y_without_{data_set_no}.npy")
    print("LOG:RUN: > data loaded.")

    # train model and weights in k-fold cross validation
    cross_validate(model, x, y, channels, data_set_no)
    print("LOG:RUN: > trained model [x]")

    # log process time
    t_end = timer()
    t_delta = t_end - t_start
    print(f"LOG:RUN: > run time: {t_delta}")

    # generate evaluation log
    evaluation_report(model, t_delta, len(channels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="model to gen, train and eval", type=int)
    parser.add_argument("channels", help="channels to ne used", type=int)
    parser.add_argument("data_set", help="data to be trained on", type=int)
    args = parser.parse_args()

    if args.channels == 1:
        channels = [0]
    elif args.channels == 2:
        channels = [0, 1]
    elif args.channels == 3:
        channels = [1]
    else:
        sys.exit()

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    main(args.model, channels, args.data_set)
