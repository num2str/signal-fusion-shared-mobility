import plux
import argparse
import db
import os
import shutil
from picamera import PiCamera
from datetime import datetime, timedelta
from device import biosignalsplux
import picam
from measure import Measure
from state import state
import serial
import datetime
import time
import random
import math
from pathlib import Path

#import pynmea2

#serial_num = "MP0619432BBBF2B"

#ser = serial.Serial(port = '/dev/ttyAMA0', baudrate = 115200, parity = serial.PARITY_NONE, stopbits = serial.STOPBITS_ONE, bytesize = serial.EIGHTBITS, timeout = 1)

#print('starting up...')

#ser.write('at+cpin=9191\r\n')
#time.sleep(3)
#ser.write('at+netopen\r\n')
#time.sleep(2)
#o = ser.read(255)


#ser.write('at+cgps=1\r\n')
#ser.flushInput()
#o = ser.read(127)


def main():
    #ArgumentParser for input -> potentiell auch direkte Eingabeabfrage??
    parser = argparse.ArgumentParser()
    parser.add_argument('--freq', dest = 'freq' , action = 'store', help = "Frequenzeingabe (1 Channel -> max 8000; 4 Channel -> max 3000)", default = None)
    parser.add_argument('--time', dest = 'time' , action = 'store', help = "Aufnahmedauer in Sekunden", default = None)
    parser.add_argument('--read', dest = 'read' , action = 'store', help = "Nummer der Messung angeben (aktuelle = 0)", default = None)
    parser.add_argument('--cam', dest = 'cam' , action = 'store', help = "Kamera starten und Name der Datei", default = None)
    parser.add_argument('--port', dest = 'port' , action = 'store', help = "Ausgabe von Port Nummer (alle = 0)", default = 0)
    parser.add_argument('--db', dest = 'db' , action = 'store', help = "nachträglich schreiben in Database", default = None)
    parser.add_argument('--radar', dest = 'radar' , action = 'store', help = "Radarsensor benutzen", default = None)
    parser.add_argument('--can', dest = 'can', action = 'store', help = "use canbus", default = None)
    parser.add_argument('--micro', dest = 'micro', action = 'store', help = "use Micro", default = None)
    args = parser.parse_args()
    print(args)
    
    #create database object and table in database
    dba = db.DB()
    dba.create_table()
    d1 = Path(os.getcwd() + "/canbus.txt")
    d3 = Path(os.getcwd() + "/Aufnahme.txt")
    if d1.is_file() == True:
        os.remove("canbus.txt")
    if d3.is_file() == True:
        os.remove("Aufnahme.txt")
    #args.freq = "500"
    #args.time = "60" 
    #Measurement start if arguments are given
    if args.freq != None and args.time != None:
        #conncet to usb device
        if args.radar != None:
            cmd = "python3 ../../acconeer-python-exploration-master/examples/processing/breathing.py -s 127.0.0.1 &" 
            os.system(cmd)
            time.sleep(2)

            
        #device = "/dev/ttyUSB0"  #comment out for bluetooth#########################
        #cmd = "sudo stty -F " + device + " 1000000 cs8 -cstopb -parenb" #comment out for bluetooth###############################
        #os.system(cmd) #comment out for bluetooth#################################
        #create device (Bluetooth)
        device = biosignalsplux("00:07:80:0F:80:05")  #0:07:80:65:E0:86"00:07:80:65:DF:DD""00:07:80:65:E0:86" device #########replace device with MAC address############### "00:07:80:0F:80:4B"
        #check if there is enough battery life 
        state.checkBattery(device) 
        #check if the maximum freqency is reached (1 channel 8000, 2 channel 5000, 3 channel 4000, 4 channel 3000 (always use 4 channel could be changed))
        state.checkInput_mess(args.freq, args.time)
        #get max ID in database from last measurement
        startID = dba.getlastmaxID()
        time.sleep(10)
        #claculate duration
        state.calc_time(args.freq, device, args.time)
        if args.micro != None:
            cmd = "arecord --format=cd --duration=900 --rate=16000 --file-type=wav voice.wav &"
            os.system(cmd)
            print("Mikro starten")
        
        if args.can != None: #test with cmd otherwise integrate complete
            cmd = "python3 ../pcan/pcanPython.py &"
            os.system(cmd)
        #Camera start if argument is given
        if args.cam != None:
            camera = PiCamera()
            cam = picam.cam()
            cam.Camera_start(camera, args.cam, args.freq)
            
        #start Measurement
        Measure.mess(device)
       # i = 0
       # if i % 1 == 0:
        #    print("sending data..")
         #   ser.write('at+cipopen=0,"TCP","134.169.38.54",3307\r\n')
          #  time.sleep(1)
           # ser.write('at+cipsend=0,\r\n')
            #time.sleep(1)
            #ser.write(output + ';\r\n')
            #time.sleep(1)
            #ser.write('at+cipclose=0\r\n')
            #o = ser.read(1024)
            #ser.write(device)
            #time.sleep(1)
            #print (output)
        
        #i += 1
        #time.sleep(0.5)
        if args.radar != None:
            print("beende Radar")
            
        if args.db != None:
            #fill db with txt Data
            Measure.db_w(dba)
            #after Measurement fill database with measureID
            dba.addMessID(startID)
            
        #close device connection   
        device.close
        if args.micro != None:
            print("Mikro beenden")

        if args.cam != None:
            #stop camera if needed
            cam.Camera_stop(camera)
            #convert to mp4
            cam.Convertion(args.cam, args.freq)
            
        state.create_savetxt()
        folder = state.read_savetxt()
        state.folder(folder)
        shutil.move("Aufnahme.txt", "%s/Aufnahme.txt" %folder)
        if args.can != None:
            shutil.move("canbus.txt", "%s/canbus.txt" %folder)
        if args.cam != None:
            cam_name = cam.Camera_name(args.cam, args.freq)
            shutil.move("%s.h264" %cam_name, "%s/%s.h264" %(folder,cam_name))
            shutil.move("%s.mp4" %cam_name, "%s/%s.mp4" %(folder,cam_name))
        if args.micro != None:
            shutil.move("voice.wav", "%s/voice.wav" %folder)
        state.overwrite_savetxt(folder)
        
    #to test camera position   
    elif args.cam != None and args.time!= None:
        camera = PiCamera()
        cam = picam.cam()
        cam.Camera_test(camera, int(args.time))
        
    #start reading/plot 
    elif args.read != None:
        #check input parameter
        state.checkInput_read(args.port)
        #print Data
        Measure.check_measure(args.read, args.port, dba)
    
    print('DONE')
    cmd = "killall python3"
    os.system(cmd)
    
if __name__ == "__main__":
    main()

