import sys
import os
import shutil
import picam
from datetime import datetime, timedelta 
from pathlib import Path

class state():
    
    #method to return battery life    
    def getBattery(device):
        return device.getBattery()
    
    #method to check if battery is full enough 
    def checkBattery(device):
        print("Akku: %d " %state.getBattery(device))
        if state.getBattery(device) < 20 and state.getBattery(device) > 0:
            print("Battery too weak.")
            #sys.exit()
    
    #method to check if DB.db exits and create
    def file_exist():
        my_file = Path(os.getcwd() + "/DB.db")
        if my_file.is_file() == False:
            open("DB.db", "w+")
    
    #method to check argparseinput for measure
    def checkInput_mess(freq, time):
        #check if freq is smaller than 3000 and a number
        if int(freq) > 3000 or int(freq) == 0 or not freq.isdigit():
            print("frequency is too high or zero(for 4 ports max. 3000 Hz) or not a number")
            sys.exit()
        if not time.isdigit():
            print("no possible duration")
            sys.exit()
            
    #method to check argparseinput for read
    def checkInput_read(port):
        if not str(port).isdigit() and int(port) > 8:
            print("no possible Port (1-4) default or zero for all ports")
            sys.exit()
    
    #method to calculate duration of Measurement
    def calc_time(freq, device, time):
        #time when measurement start
        print("Start um ", datetime.now().time())
        #set device time and frequency for callback function
        device.time = int(time) 
        device.frequency = int(freq) #1000
        
    def create_savetxt():
        my_file = Path(os.getcwd() + "/savefile.txt")
        if my_file.is_file() == False:
            file = open("savefile.txt", "w+")
            file.write("Aufnahme_1")
            
    def read_savetxt():
        file = open("savefile.txt", "r")
        return(file.read())
    
    def overwrite_savetxt(old_num):
        file = open("savefile.txt", "w")
        number = int(old_num.split("_")[1]) + 1
        file.write("Aufnahme_" + str(number))
        
    def folder(folder):
        my_path = Path(os.getcwd() + "/" + folder)
        if my_path.is_dir() == False:
            os.mkdir(folder)

        
        
