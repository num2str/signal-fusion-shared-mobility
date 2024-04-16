import os

# this skript can help to set up a folder structure for the preprocessing
def main():  
    data_folder = '../../test_data'  # configure path where to put everything
    if not os.path.exists(data_folder):
        os.makedirs(data_folder)

    subfolder = {
        'annotations': [],
        'merged': [],
        'preprocessed': [],
        'staple_in': [],
        'staple_out': []
    }
    for folder in subfolder.keys():
        full_path = data_folder + '/' + folder
        if not os.path.exists(full_path):
            os.makedirs(full_path)

        for folder2 in subfolder[folder]:
            full_path = data_folder + '/' + folder + '/' + folder2
            if not os.path.exists(full_path):
                os.makedirs(full_path)


if __name__ == '__main__':
    main()
