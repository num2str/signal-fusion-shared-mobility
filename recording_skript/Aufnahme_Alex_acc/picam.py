import os
from picamera import PiCamera
import time

class cam():
    def __init__(self):
        #Camera Framerate
        self.framerate = 20
        #Camera Resolution
        self.resolution = (1280,720) #1920,1080 720,480 , 1280,720
        self.extension = ".h264"
        self.path = os.getcwd() + "/"
        
    #method to start camera
    def Camera_start(self, camera, name, freq):
        #name Recording to given name
        video_name = "%s_mit_%sHz" %(name,freq)
        #set Framerate and Resolution
        camera.framerate = self.framerate
        camera.resolution = self.resolution
        print("Kamera gestartet")
        #start preview and recording 
        camera.start_preview(fullscreen = False, window = (900,-200,1000,1000)) #, rotation = 180
        camera.start_recording(self.path + video_name + self.extension)
        
    #method to convert the .h264 file into a mp4 -> aktuell 25 fps, wechseln zu 15 ?
    def Convertion(self, name, freq):
        #name Recording to given name
        video_name = "%s_mit_%sHz" %(name,freq)
        # convert h264 to mp4
        # MP4 Box muss installiert werden. Befehl ist sudo apt-get install gpac
        cmd = "MP4Box -add "+ self.path + video_name + self.extension + ":fps=%d " %self.framerate + self.path + video_name + ".mp4"
        os.system(cmd)
        print("Video convertion sucessful.")
    
    #method to stop camera 
    def Camera_stop(self, camera):
        camera.stop_recording()
        camera.stop_preview()
        
        
    def Camera_test(self, camera, dura):
        #set Resolution and Framerate 
        camera.framerate = self.framerate
        camera.resolution = self.resolution
        #start preview to get correct camera position
        camera.start_preview()
        time.sleep(dura)
        camera.stop_preview()
    
    def Camera_name(self,name,freq):
        video_name = "%s_mit_%sHz" %(name,freq)
        return video_name
    
                #if nseq > 0:
                #print(before[nseq - 1])
                #if abs(before[nseq-1] - data[1]) > 30000:
                #    for i in range(0,100):
                #        print("Hände falsch")
                #if abs(ref[nseq-1] - data[0]) > 300000:
                 #   for i in range(0,100):
                  #      print("Referenz falsch")
