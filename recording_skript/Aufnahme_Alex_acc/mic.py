import os
import time

cmd = "arecord --format=cd --duration=10 --rate=16000 --file-type=wav sample.wav &"
os.system(cmd)
print("test")
time.sleep(10)
print("test2")
