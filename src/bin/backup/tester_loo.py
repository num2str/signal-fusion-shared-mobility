from timeit import default_timer as timer
import utils
import os.path as path
import numpy as np

# import models and general CNN functions
import cnn_functions
import combination as vf_kf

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

# ADJUSTABLE VARIABLES


# TEST_SET_NO = 0 # IMPORTANT
# SUBJECT = "0001"  # IMPORTANT

# TEST_SET_NO = 3 # IMPORTANT
# SUBJECT = "0311"  # IMPORTANT

# TEST_SET_NO = 6 # IMPORTANT
# SUBJECT = "0511"  # IMPORTANT

# TEST_SET_NO = 9 # IMPORTANT
# SUBJECT = "1011"  # IMPORTANT

# TEST_SET_NO = 12 # IMPORTANT
# SUBJECT = "1231"  # IMPORTANT

# TEST_SET_NO = 15 # IMPORTANT
# SUBJECT = "1431"  # IMPORTANT

# TEST_SET_NO = 18 # IMPORTANT
# SUBJECT = "1501"  # IMPORTANT

# TEST_SET_NO = 20 # IMPORTANT
# SUBJECT = "1571"  # IMPORTANT

# TEST_SET_NO = 23 # IMPORTANT
# SUBJECT = "1731"  # IMPORTANT

# TEST_SET_NO = 26 # IMPORTANT
# SUBJECT = "2001"  # IMPORTANT

# TEST_SET_NO = 29 # IMPORTANT
# SUBJECT = "2051"  # IMPORTANT

# TEST_SET_NO = 32 # IMPORTANT
# SUBJECT = "2201"  # IMPORTANT

# TEST_SET_NO = 35 # IMPORTANT
# SUBJECT = "2291"  # IMPORTANT

# TEST_SET_NO = 38 # IMPORTANT
# SUBJECT = "3001"  # IMPORTANT

# TEST_SET_NO = 41 # IMPORTANT
# SUBJECT = "4241"  # IMPORTANT

# TEST_SET_NO = 44 # IMPORTANT
# SUBJECT = "4461"  # IMPORTANT

# TEST_SET_NO = 48 # IMPORTANT
# SUBJECT = "7321"  # IMPORTANT

# TEST_SET_NO = 51 # IMPORTANT
# SUBJECT = "7521"  # IMPORTANT

TEST_SET_NO = 54 # IMPORTANT
SUBJECT = "7651"  # IMPORTANT


record_type = "motion"  # pick record type; e.g. "rest" or "motion"
_NO = 2  # set number of channels/signals ==> default/max value is 4
pp = False  # set to False in case to skip post processing
combine = False # set False when not using the combination mode
if not combine:
    model = model_dir  # pick whatever model should be tested; make sure its imported before
# don't change anything below
else:
    model = model_dir
    model2 = model_dir1
    model3 = model_dir2

# PATH VARIABLES
PARENT_DIR = path.abspath(path.join("../.."))
PATH_TO_TEST = f'{PARENT_DIR}/data/preprocessed/test/{record_type}/'
PATH_TO_MODELS = f'../model/'


def check_false_pulses(grouped_indeces, predictions, mode):

    """
    > sublist contains all succeeding false predicted {0} or {1} (grouped)
    > for each such group the preceeding and succeeding value, which is predicted correctly, is checked
    > for 0-groups holds: if those values are 1 the 0-group needs to corrected (inverted pulse),
      if one of the values is not a 1 then, the 0-group can be discarded
    > for 1-groups (possible spurious pulses) its vice versa
    """

    if mode == 0:
        cp = 1
    else:
        cp = 0

    for sublist in grouped_indeces:
        first, last = sublist[0], sublist[-1]
        if not (predictions[first-1] == cp and (last + 1 == len(predictions) or predictions[last+1] == cp)):
            grouped_indeces.remove(sublist)

    return grouped_indeces


def correct_predictions(predictions, index, mode):

    if mode == 0:
        correction = 1
    else:
        correction = 0

    # predictions = [correction if i in index else predictions[i] for i in range(len(predictions))]
    for i in range(len(predictions)):
        if i in index:
            predictions[i] = correction

    return predictions


def post_processing(predictions, targets):

    import re
    from collections import Counter

    no_match = np.where(predictions != targets)[0]

    # all false
    all_ones = np.where(predictions[no_match] == 1)[0]
    all_ones = no_match[all_ones]

    all_zeros = np.where(predictions[no_match] == 0)[0]
    all_zeros = no_match[all_zeros]

    if len(all_zeros) > 0:
        print("=> remove inverted pulses")
        # group all no-matched 0-labels by an increasing index
        group_false_zeros = utils.group_by_increasing_index(all_zeros)

        # remove all groups greater than 3 members and check for inverted pulses
        group_false_zeros = [group for group in group_false_zeros if len(group) <= 3]
        group_false_zeros = check_false_pulses(group_false_zeros, predictions, 0)

        # transform list of sublist into regular list
        false_zeros_index = [element for sublist in group_false_zeros for element in sublist]

        # switch labels from 0 to 1
        predictions = correct_predictions(predictions, false_zeros_index, 0)

    if len(all_ones) > 0:
        print("=> remove spurious pulses")
        # group all no-matched 1-labels by an increasing index
        group_false_ones = utils.group_by_increasing_index(all_ones)

        # remove all groups greater than 50 members
        group_false_ones = [group for group in group_false_ones if len(group) <= 50]
        group_false_ones = check_false_pulses(group_false_ones, predictions, 1)

        # transform list of sublist into regular list
        false_one_index = [element for sublist in group_false_ones for element in sublist]

        # switch label from 1 to zero
        predictions = correct_predictions(predictions, false_one_index, 1)

    return predictions


def run():

    import re
    x_test = [0,0,0,0]
    t_start = timer()

    print(f"\n#----- TESTING {model.MODEL_NAME.upper()} MODEL-----#")

    # get test data set

    full_x_name = PATH_TO_TEST + f'test_{SUBJECT}_x_{TEST_SET_NO}.npy'
    full_y_name = PATH_TO_TEST + f'test_{SUBJECT}_y_{TEST_SET_NO}.npy'
    x = np.load(full_x_name)
    y = np.load(full_y_name)

    # select channels to train on
    if _NO and combine:
        x_test_basic = cnn_functions.format_input_data(x, _NO, model.MODEL_NAME)
        x_test_sbsf = cnn_functions.format_input_data(x, _NO, model2.MODEL_NAME)
        x_test_kbsf = cnn_functions.format_input_data(x, _NO, model3.MODEL_NAME)

        # K = x_test.shape[2]
        print(f"> Data for {SUBJECT} loaded.")
        print(f"> Number of signals used: {len(x_test_basic)}")
        print(f"> Number of segments: {len(x_test_basic[0])}")
    else:
        x_test = cnn_functions.format_input_data(x, _NO, model.MODEL_NAME)

        # K = x_test.shape[2]
        print(f"> Data for {SUBJECT} loaded.")
        print(f"> Number of signals used: {len(x_test)}")
        print(f"> Number of segments: {len(x_test[0])}")

    # ----- VISUALIZE FEATURE MAP -----
    # for deeper analysis
    # => toggle off if not needed by commenting out the following row
    # if not x_name == "2912":
    #    continue
    # cnn_functions.visualize_feature_map(x_test, y, record_type, model.MODEL_NAME, K)
    # ----- END -----

    # combination mode
    if combine:
        print(f"> Predict classes based on combination of all methods [~]")

        load_model = cnn_functions.load_cnn(record_type, model.MODEL_NAME, TEST_SET_NO, _NO)
        print(f"> Model {model.MODEL_NAME} loaded.")

        probabilities = cnn_functions.predict(model=load_model, x_test=x_test_basic)
        predictions_basic = [int(round(pr[0])) for pr in probabilities]

        load_model_1 = cnn_functions.load_cnn(record_type, model2.MODEL_NAME, TEST_SET_NO, _NO)
        print(f"> Model {model2.MODEL_NAME} loaded.")

        probabilities_1 = cnn_functions.predict(model=load_model_1, x_test=x_test_sbsf)
        predictions_sbsf = [int(round(pr[0])) for pr in probabilities_1]

        load_model_2 = cnn_functions.load_cnn(record_type, model3.MODEL_NAME, TEST_SET_NO, _NO)
        print(f"> Model {model3.MODEL_NAME} loaded.")

        probabilities_2 = cnn_functions.predict(model=load_model_2, x_test=x_test_kbsf)
        predictions_kbsf = [int(round(pr[0])) for pr in probabilities_2]

        final_predictions = vf_kf.combined(predictions_basic, predictions_sbsf, predictions_kbsf)

        assert len(final_predictions) == len(y)

        results = utils.evaluate_performance(final_predictions, y)

    # single mode
    else:
        load_model = cnn_functions.load_cnn(record_type, model.MODEL_NAME, TEST_SET_NO, _NO)
        print(f"> Model {model.MODEL_NAME} loaded.")

        # predict with CNN using a trained model
        probabilities = cnn_functions.predict(model=load_model, x_test=x_test)

        if "vf" in model.MODEL_NAME:
            print(f"> Predict classes based on voting [~]")
            probabilities = np.array(probabilities)
            predictions = vf_kf.voter(probabilities)

            assert len(predictions) == len(y)

            predict_scoring = load_model.evaluate(x_test, y, verbose=0)
            results = utils.evaluate_performance(predictions, y, predict_scoring)

        elif "kf" in model.MODEL_NAME:
            print(f"> Predict classes based on confidence [~]")
            probabilities = np.array(probabilities)
            predictions = vf_kf.confidence(probabilities, 0.5)

            assert len(predictions) == len(y)

            predict_scoring = load_model.evaluate(x_test, y, verbose=0)
            results = utils.evaluate_performance(predictions, y, predict_scoring)

        else:
            print(f"> Predict classes based on features [~]")

            predictions = [int(round(pr[0])) for pr in probabilities]
            predictions = np.array(predictions)

            assert len(predictions) == len(y)

            # print and save prediction report
            print("> Evaluate and print scores")

            predict_scoring = load_model.evaluate(x_test, y, verbose=0)

            results = utils.evaluate_performance(predictions, y, predict_scoring)

        # apply post processing ==> find inverted and spurious pulses
        if pp:
            print("> Post-processing")
            predictions = post_processing(predictions, y)    
    # modify result vector and print evaluation
     # Only for one model if loop
    
    if type(x_test) == np.ndarray:
        no_sig = x_test.shape[2]
    else:
        no_sig = len(x_test)
    
    results.insert(0, pp)
    results.insert(1, SUBJECT)
    
    # Only for one model "results.insert(2, no_sig)"
    results.insert(2, no_sig)

    # Only for combined
    # results.insert(2, 2)
    
    utils.export_to_excel(results, record_type)
    print("---------------------")

    t_end = timer()
    t_delta = t_end - t_start
    print(f"\n\n> run time: {t_delta}")


if __name__ == "__main__":
    run()

