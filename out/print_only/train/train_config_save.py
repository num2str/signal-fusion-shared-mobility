import os.path as path

# model configuration location
MODEL_BASIC = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_basic.py"
MODEL_SBSF = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_sbsf.py"
MODEL_KBSF = "/home/y0088166/sensor-fusion-hr-phoenix-cluster/src/model/model_kbsf.py"


# -------------------------- configs for loo --------------------------------------------------------------
SEED = 2302  # set seed number for reproduction

# PATH VARIABLES
PARENT_DIR = path.abspath(path.join("../.."))
PATH_TO_TRAIN = f"../../../../../work/y0088166/data/preprocessed/print_only/train/"
MODEL_SAVE_DIR = f"{PARENT_DIR}/out/print_only/train/"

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
    #10,
    #11,
    #12,
    #13,
    #14
]


# --------------------------  configs for utils --------------------------------------------------------------
CHANNEL_PERMUTATIONS = [
    [0],
    [0, 1],
    [1]
]


# --------------------------  configs for tester_loo --------------------------------------------------------------

# PATH VARIABLES
PATH_TO_TEST = f"../../../../../work/y0088166/data/preprocessed/print_only/test/"
TRAINED_MODEL_PATH = "out/print_only/train"
RECORD_TYPE = "print_only"  # for naming purpose of exel

COMBINE = False  # unused

PP = False  # set to False in case to skip post processing

SUBJECT_TESTSET_COMBINATIONS = {
    "print_only": (
    #    ("0000", 0),
    #    ("0001", 1),
    #    ("0002", 2),
    #    ("0003", 3),
        ("0004", 0),
        ("0005", 1),
    #    ("0006", 6),
    #    ("0007", 7),
    #    ("0008", 8),
    #    ("0009", 9),
        ("0010", 2),
        ("0011", 3),
    #    ("0012", 12),
    #    ("0013", 13),
    #    ("0014", 14),
    #    ("0015", 15),
    #    ("0016", 16),
    #    ("0017", 17),
    #    ("0018", 18),
    #    ("0019", 19),
        ("0020", 4),
        ("0021", 5),
        ("0022", 6),
        ("0023", 7),
    #    ("0024", 24),
    #    ("0025", 25),
    #    ("0026", 26),
    #    ("0027", 27),
        ("0028", 8),
        ("0029", 9)
    )

    #"IR":(
    #    ("0002", 0),
    #    ("0006", 1),
    #    ("0008", 2),
    #    ("0011", 3),
    #    ("0014", 4),
    #)
}

# --------------------------  configs for ger_visuals_tester_loo --------------------------------------------------------------

# 1 for basic
# 2 for sbsf
# 3 for kbsf
# 4 for combined
CHOOSE_MODEL = 3
VISUAL_PATH = "../../out/peak_visuals/"
