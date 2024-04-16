import os.path as path

# model configuration location
MODEL_BASIC = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_basic.py"
MODEL_SBSF = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_sbsf.py"
MODEL_KBSF = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_kbsf.py"


# -------------------------- configs for loo --------------------------------------------------------------
SEED = 2302  # set seed number for reproduction

# PATH VARIABLES
PARENT_DIR = path.abspath(path.join("../.."))
PATH_TO_TRAIN = f"../../../../../work/y0088166/data/preprocessed/ST/train/"
MODEL_SAVE_DIR = f"{PARENT_DIR}/out/ST/train/"

IS_PLOTTING = 0  # 1: plot training results, 0: no plotting

# train Parameter
BATCH_SIZE = 30
EPOCHS = 100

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
    10,
    11,
    12,
    13,
    14
]


# --------------------------  configs for utils --------------------------------------------------------------
CHANNEL_PERMUTATIONS = [
    [0],
    [0, 1],
    [1],
]


# --------------------------  configs for tester_loo --------------------------------------------------------------

# PATH VARIABLES
PATH_TO_TEST = f"../../../../../work/y0088166/data/preprocessed/ST/test/"
TRAINED_MODEL_PATH = "out/ST/train"
RECORD_TYPE = "ST"  # for naming purpose of exel

COMBINE = False  # unused

PP = False  # set to False in case to skip post processing

SUBJECT_TESTSET_COMBINATIONS = {
    "ST": (
        #("0000", 0),
        ("0001", 0),
        #("0002", 2),
        ("0003", 1),
        #("0004", 4),
        ("0005", 2),
        #("0006", 6),
        ("0007", 3),
        #("0008", 8),
        ("0009", 4),
        #("0010", 10),
        ("0011", 5),
        #("0012", 12),
        #("0013", 13),
        ("0014", 6),
        ("0015", 7),
        #("0016", 16),
        #("0017", 17),
        ("0018", 8),
        ("0019", 9),
        #("0020", 20),
        #("0021", 21),
        ("0022", 10),
        ("0023", 11),
        #("0024", 24),
        ("0025", 12),
        #("0026", 26),
        ("0027", 13),
        #("0028", 28),
        ("0029", 14)
    )

    #"IR":(
    #    ("0004", 0),
    #    ("0005", 1),
    #    ("0006", 2),
    #    ("0012", 3),
    #    ("0013", 4),
    #    ("0014", 5),
    #)
}

# --------------------------  configs for ger_visuals_tester_loo --------------------------------------------------------------

# 1 for basic
# 2 for sbsf
# 3 for kbsf
# 4 for combined
CHOOSE_MODEL = 3
VISUAL_PATH = "../../out/peak_visuals/"
