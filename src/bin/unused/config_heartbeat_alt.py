# Paths
SIGNAL_FILELOCATION = "../../../../../work/y0088166/data_alt/merged/*"  # mit /* !
ANNOTATIONS_FILELOCATION = "../../../../../work/y0088166/data_alt/annotations/*"  # mit /* !
XLSX_FILELOCATION = f"../../out_alt/heartbeat_delta"  # ohne .xlsx !
MODEL_PATH = "../../out_alt/*"

# Signal Position
ID_REF = 1
ID_ECG = 2
ID_PPG = 3

# Naming Filter
NAMING_FILTER = True

# Save result_dict for more statistics
SAVE_RESULT_DICT = True
RESULT_DICT_PATH = '../../out_alt/result_dict.pkl'

# Exel
XLSX_HEADERS = ["Model Typ", 
                "MEAN Beat-Δ 1", "MEAN Beat-% 1", "STD Beat-Δ 1", "STD Beat-% 1", " ",
                "MEAN Beat-Δ 2", "MEAN Beat-% 2", "STD Beat-Δ 2", "STD Beat-% 2", " ",
                "MEAN Beat-Δ 3", "MEAN Beat-% 3", "STD Beat-Δ 3", "STD Beat-% 3", " ",
                "MEAN Beat-Δ 4", "MEAN Beat-% 4", "STD Beat-Δ 4", "STD Beat-% 4", " ",
                "MEAN Beat-Δ 5", "MEAN Beat-% 5", "STD Beat-Δ 5", "STD Beat-% 5", " ",
                "1: meine idee, 2: find_peaks, 3: mvg_conv, 4: mvg_avg, 5: binary mvg_avg"]

# Window_Slicer
WINDOW_SIZE = 501
OVERLAP = 20
NUM_SIGNALS = 1  # unused

# Beat-detection-methods
BEAT_THRESHOLD = 0.8
PEAK_NUMBER_THRESHOLD = round(OVERLAP / 10)

MAF_WINDOW_SIZE = 3
MIN_PEAK_DIST = 15
JUST_FIND_PEAK_MIN_HEIGHT = 0.9
MVG_FILTER_FIND_PEAK_MIN_HEIGHT = 0.3
CONV_FILTER_MASK = [0.5, 1, 0.5]  # [0.2, 0.8, 1, 0.8, 0.2]
