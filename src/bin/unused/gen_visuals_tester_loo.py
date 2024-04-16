from timeit import default_timer as timer
import numpy as np

# import models and general CNN functions
import cnn_functions
import combination as vf_kf

import importlib.util
import config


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


def export_to_txt(predictions):
    np.save(f"{config.VISUAL_PATH}visual", predictions)


def run(model, subject_id, test_set_no, channels, condition):

    x_test = []
    t_start = timer()

    #print(f"\n#----- TESTING {model.MODEL_NAME.upper()} MODEL-----#")

    # get test data set
    full_x_name = config.PATH_TO_TEST + f"test_{subject_id}_x_{test_set_no}.npy"
    full_y_name = config.PATH_TO_TEST + f"test_{subject_id}_y_{test_set_no}.npy"
    x = np.load(full_x_name)
    y = np.load(full_y_name)

    if len(channels) and config.CHOOSE_MODEL == 4:
        x_test.append(cnn_functions.format_input_data(x, len(channels), model[0].MODEL_NAME, channels))
        x_test.append(cnn_functions.format_input_data(x, len(channels), model[1].MODEL_NAME, channels))
        x_test.append(cnn_functions.format_input_data(x, len(channels), model[2].MODEL_NAME, channels))

        # K = x_test.shape[2]
        print(f"> Data for {subject_id} loaded.")
        print(f"> Number of signals used: {len(x_test)}")
        print(f"> Number of segments: {len(x_test[0])}")
    else:
        x_test = cnn_functions.format_input_data(x, len(channels), model.MODEL_NAME, channels)
        print(f"> Data for {subject_id} loaded.")
        print(f"> Number of signals used: {len(x_test)}")
        print(f"> Number of segments: {len(x_test[0])}")

    # combination mode
    if config.CHOOSE_MODEL == 4:
        print(f"> Predict classes based on combination of all methods [~]")

        predictions = []

        for model_index, _model in enumerate(model):

            load_model = cnn_functions.load_cnn(
                _model.MODEL_NAME, test_set_no, len(channels), channels
            )
            print(f"> Model {_model.MODEL_NAME} loaded.")

            probabilities = cnn_functions.predict(model=load_model, x_test=x_test[model_index])
            predictions.append([int(round(pr[0])) for pr in probabilities])

        final_predictions = vf_kf.combined(predictions[0], predictions[1], predictions[2])

        assert len(final_predictions) == len(y)

        # save to .txt
        export_to_txt(final_predictions)

    # single mode
    else:
        load_model = cnn_functions.load_cnn(
            model.MODEL_NAME, test_set_no, len(channels), channels
        )
        print(f"> Model {model.MODEL_NAME} loaded.")

        # predict with CNN using a trained model
        probabilities = cnn_functions.predict(model=load_model, x_test=x_test)

        print(f"> Predict classes based on features [~]")

        predictions = [int(round(pr[0])) for pr in probabilities]
        predictions = np.array(predictions)

        assert len(predictions) == len(y)

        # save to .txt
        export_to_txt(predictions)

        # print and save prediction report
        print("> Evaluate and print scores")

    print("---------------------")

    t_end = timer()
    t_delta = t_end - t_start
    print(f"\n\n> run time: {t_delta}")


def main():

    print(f"LOG:MAIN:INFO Executing main(), combine is {config.COMBINE}")

    model_dirs = import_models()

    if config.CHOOSE_MODEL < 4:
        model = model_dirs[config.CHOOSE_MODEL]
        print(f"LOG:MAIN:INFO Choose Model {model_name}")

        for channels in config.CHANNEL_PERMUTATIONS:
            _NO = len(channels)
            print(f"LOG:MAIN:INFO Choose channels {channels} of length {_NO}")

            for condition, pair in config.SUBJECT_TESTSET_COMBINATIONS.items():
                for subject_id, test_set_no in pair:

                    print(f"LOG:MAIN:INFO Run {model.MODEL_NAME}{condition}{channels}{subject_id}{test_set_no}")
                    run(model, subject_id, test_set_no, channels, condition)

    if config.COMBINE:

        for channels in config.CHANNEL_PERMUTATIONS:
            _NO = len(channels)
            print(f"LOG:MAIN:INFO Chose channels {channels} of length {_NO}")

            for condition, pair in config.SUBJECT_TESTSET_COMBINATIONS.items():
                for subject_id, test_set_no in pair:

                    print(f"LOG:MAIN:INFO Run COMBINED_MODELS {condition}{channels}{subject_id}{test_set_no}")
                    run(model_dirs, subject_id, test_set_no, channels, condition)

    print("LOG:INFO ALL DONE")


if __name__ == "__main__":
    print("LOG:INFO Starting script")
    main()
