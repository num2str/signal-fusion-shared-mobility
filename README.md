# eScooter-Heartbeat-Sensor-Fusion

## Description
This repository enables the creation of ground truth data from measurement data recorded on an e-scooter using the STAPLE algorithm.
These ground truth labels can then be used to train and test neural networks. Additionally, heartbeat detection can be performed directly on the recorded measurement data.

## Installation
Python version used: 3.10.9

Conda packages installed:
- tensorflow-gpu
- scikit-learn
- matplotlib
- openpyxl
- pandas

## Usage

## Important Files
- Start_STPLE_ecg.m + libs (folder)
  STAPLE algorithm implemented in MATLAB

- npy_writer.py
  Converts recorded signals and STAPLE-detected R-peaks into the format required for preprocessing

- preprocessing.py + configs_prep*.py
  Processes the converted data into training and test datasets

- loo.py + configs*.py
  Handles the training of all networks. Various parameters can be configured in the configs*.py files

- gen_train_eval_model.py
  Executes the training of a single network (called multiple times by loo.py)

- tester_loo.py
  Tests the trained networks using the test datasets and exports results into multiple Excel files

- fazit_all_test.py
  Aggregates all Excel results from the testing phase

- heartbeat_combined.py
  Performs heartbeat detection on recorded signals and outputs results as an Excel file

- config_heartbeat.py
  Defines paths and parameters for heartbeat_combined.py

- utils.py
  Contains helper functions used by other scripts

- cnn_functions.py
  Contains functions used by other scripts

- combinations.py
  Contains functions used by other scripts

- run_all_gpu.job
  Bash script that executes the entire pipeline sequentially. Follow this script and its comments carefully!

-> run_all_gpu.job serves as the main execution guide

## File Structure
out/
Contains all trained models, Excel evaluations, and pickled test results for visualization

src/
Contains all scripts for preprocessing, training, testing, and evaluation

- src/bin/
  Scripts for training, testing, and evaluation

- src/model/
  Model definitions

- src/preprocessing/
  Preprocessing scripts

## Recording Script
The Python code for recording measurements is located in the recording folder.
Using the StartFile*.sh scripts, measurements can be conveniently started from a Raspberry Pi. The code should already be deployed on the Raspberry Pi.

- StartFile_acc.sh
  Starts a 15-minute recording with video

- StartFile_IR.sh
  Starts a 2-minute recording without video

- Aufnahme_Alex_acc/plot_ecg_acc.py
  Script for visualizing recorded data for testing purposes

## Tips and Tricks
- Choose a storage location with a lot of space, as the training datasets can become very large.
