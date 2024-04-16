import os.path as path

# model configuration location
MODEL_BASIC = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_basic.py"
MODEL_SBSF = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_sbsf.py"
MODEL_KBSF = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_kbsf.py"


# -------------------------- configs for loo --------------------------------------------------------------
SEED = 2302  # set seed number for reproduction

# PATH VARIABLES
PARENT_DIR = path.abspath(path.join("../.."))
PATH_TO_TRAIN = f"../../../../../work/y0088166/data/preprocessed/draht_only/train/"
MODEL_SAVE_DIR = f"{PARENT_DIR}/out/draht_only/train/"

IS_PLOTTING = 0  # 1: plot training results, 0: no plotting

# train Parameter
BATCH_SIZE = 30
EPOCHS = 100

# put in all numbers of datasets you want to train NNs on, that are located in your PATH_TO_TRAIN (e.g. train_x_without_8.txt -> 8)
EXCLUDED_DATASET = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    #10,
    #11,
    #12,
    #13,
    #14
]


# --------------------------  configs for utils --------------------------------------------------------------
# choose all the channel permuatations for training models (0 -> ECG, 1 -> PPG)
CHANNEL_PERMUTATIONS = [
    [0],
    [0, 1],
    [1]
]


# --------------------------  configs for tester_loo --------------------------------------------------------------

# PATH VARIABLES
PATH_TO_TEST = f"../../../../../work/y0088166/data/preprocessed/draht_only/test/"
TRAINED_MODEL_PATH = "out/draht_only/train"
RECORD_TYPE = "draht_only"  # for naming purpose of exel

PP = False  # set to False in case to skip post processing

# list all testing data that belongs to the training data (e.g. test_0002_x_2 -> ("0002", 2))
# the dictionary key is just for naming purpose
SUBJECT_TESTSET_COMBINATIONS = {
    "draht_only": (
        ("0000", 0),
        ("0001", 1),
    #    ("0002", 2),
    #    ("0003", 3),
    #    ("0004", 4),
    #    ("0005", 5),
        ("0006", 2),
        ("0007", 3),
    #    ("0008", 8),
    #    ("0009", 9),
    #    ("0010", 10),
    #    ("0011", 11),
        ("0012", 4),
        ("0013", 5),
        ("0014", 6),
        ("0015", 7),
    #    ("0016", 16),
    #    ("0017", 17),
    #    ("0018", 18),
    #    ("0019", 19),
    #    ("0020", 20),
    #    ("0021", 21),
    #    ("0022", 22),
    #    ("0023", 23),
        ("0024", 8),
        ("0025", 9),
    #    ("0026", 26),
    #    ("0027", 27),
    #    ("0028", 28),
    #    ("0029", 29)
    )

    #"IR":(
    #    ("0000", 0),
    #    ("0004", 1),
    #    ("0007", 2),
    #    ("0009", 3),
    #    ("0012", 4),
    #)
}


