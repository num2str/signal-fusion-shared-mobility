import os.path as path

# specify if test and/or train data should be generated
IS_TRAIN = True
IS_TEST = True

# set numpy seed for reproduction
SEED = 3010

PARENT_DIR = "../../../../../work/y0088166"

LOCAL_DATA_DIR = f"{PARENT_DIR}/data/merged/"
LOCAL_ANT_DIR = f"{PARENT_DIR}/data/annotations/"

LOCAL_SAVE_DIR = f"{PARENT_DIR}/data/preprocessed/print_only/"

FRAME_RATE = 500
WINDOW_SIZE = 501  # size of snippet windows
OVERLAP = [10, 2]  # overlap of snippets in samples ==> index{0} = train, index{1} = test
NUM_SIGNALS = 2  # choose the number of signals extracted from the merged data set; relates to the "_pick" parameter

# pick the ppg position in the datafile
# 1=ref_ecg, 2=ecg, 3=ppg (Versuchsstudie)
# 1=ref_ecg, 2=ecg, 3=acc_x, 4=acc_y, 5=acc_z, 6=ppg (Evaluationsstudie)
PICK = 6


# if ecg and ppg should be band filtered
USE_FILTER = False

# filter all the available data bei name -> if empty: all data is used
INCLUDED_DATA_STRING = "_print"