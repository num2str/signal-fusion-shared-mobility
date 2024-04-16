import os
import importlib.util

import json
import pandas as pd
import shutil

import config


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
    if not os.path.exists(config.MODEL_SAVE_DIR):
        os.makedirs(config.MODEL_SAVE_DIR)
    shutil.copy("config.py", f"{config.MODEL_SAVE_DIR}/train_config_save.py")

    for model_index, model in enumerate(model_dir[start_model_index:]):
        print(f"LOG:MAIN:INFO: {model.MODEL_NAME}")

        for channels in config.CHANNEL_PERMUTATIONS[start_channels_index:]:
            print(f"LOG:MAIN:INFO: Channels={channels}")
            _NO = len(channels)

            for EXCLUDED_DATA_SET_NO in included_dataset_numbers[start_included_index:]:
                print(f"LOG:MAIN:INFO: Excluded number: {EXCLUDED_DATA_SET_NO}")
                print("============================================================")
                print(
                    f"LOG:MAIN: Run model ({model}) with channels {channels} (#{_NO}) and excluded {EXCLUDED_DATA_SET_NO}\n")
                print("============================================================")

                channelmarker = 1
                if len(channels) == 2:
                    channelmarker = 2
                if channels[0] == 1:
                    channelmarker = 3

                # Now run
                #run(model, channels)
                cmd = f"python ./gen_train_eval_model.py {model_index} {channelmarker} {EXCLUDED_DATA_SET_NO}"
                os.system(cmd)
                print(
                    f"LOG:MAIN: writing to csv model_index;{channels};{EXCLUDED_DATA_SET_NO}"
                )

                csv_log_update(model_dir.index(model), channels, EXCLUDED_DATA_SET_NO)

            start_included_index = 0

        start_channels_index = 0

    print("LOG:MAIN:INFO: All done.")


if __name__ == "__main__":
    main()
