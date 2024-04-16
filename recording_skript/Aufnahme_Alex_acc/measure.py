import matplotlib.pyplot as plt
import db
from datetime import datetime
import time
from state import state

class Measure():
    #method to start measurement
    def mess(device):
        print('Aufnahme wird gestartet...')
        #start measurement with given frequency and sampling resolution 16 / 8 -> 65536 / 256 range and portmask(bit 0000 -> 1111)
        device.start(device.frequency, 371, 16) #0xFF -> 8Channel 0x0F -> 4 Channel 0x7F -> 7 Channel 0x07 -> 3 Channel 263 -> 3Channel + 9
        device.loop()
        print('Messung done')
        
    def read(re):
        datei = open("Aufnahme_%s/Aufnahme.txt" %re,"r")
        data_nseq = []
        data_1 = []
        data_2 = []
        data_3 = []
        data_4 = []
        data_5 = []
        data_6 = []
        #data_7 = []
        #data_8 = []
        #data_9 = []
        #go through all lines in txt and read out all data
        for zeile in datei:
            data_nseq.append(int(zeile[1:10]))
            data_1.append(int(zeile[11:16]))
            data_2.append(int(zeile[17:22]))
            data_3.append(int(zeile[23:28]))
            data_4.append(int(zeile[29:34]))
            data_5.append(int(zeile[35:40]))
            data_6.append(int(zeile[41:46]))
            #data_7.append(int(zeile[47:52]))
            #data_8.append(int(zeile[53:58]))
            #data_9.append(int(zeile[59:64]))
        datei.close()
        #assign to new name, not necesary
        X_Achse = data_nseq
        Y_Achse1 = data_1
        Y_Achse2 = data_2
        Y_Achse3 = data_3
        Y_Achse4 = data_4
        Y_Achse5 = data_5
        Y_Achse6 = data_6
        Y_Achse7 = data_7
        Y_Achse8 = data_8
        Y_Achse9 = data_9
        plt.plot(X_Achse,Y_Achse1)
        plt.plot(X_Achse,Y_Achse2)
        plt.plot(X_Achse,Y_Achse3)
        plt.plot(X_Achse,Y_Achse4)
        plt.plot(X_Achse,Y_Achse5)
        plt.plot(X_Achse,Y_Achse6)
        plt.plot(X_Achse,Y_Achse7)
        plt.plot(X_Achse,Y_Achse8)
        plt.plot(X_Achse,Y_Achse9)
        plt.savefig('./Aufnahme.png')
        plt.title("ohneDB")
        plt.show()    
        #method to read data
    
    #read from database
    def read_DB(ID, dba, port):
        print('Auslesen wird gestartet...')
        #read all measurements
        if ID == "alle":
            Daten = dba.readall()
        #read measurement with given id
        else:
            Daten = dba.read(ID)
        #possibility to show data in graph and save as png
        X_Achse = Daten[0]
        Y_Achse1 = Daten[1]
        Y_Achse2 = Daten[2]
        Y_Achse3 = Daten[3]
        Y_Achse4 = Daten[4]
        Y_Achse5 = Daten[5]
        Y_Achse6 = Daten[6]
        Y_Achse7 = Daten[7]
        Y_Achse8 = Daten[8]
        Y_Achse9 = Daten[9]
        plt.title("mitDB")
        if int(port) == 0: 
            plt.plot(X_Achse,Y_Achse1)
            plt.plot(X_Achse,Y_Achse2)
            plt.plot(X_Achse,Y_Achse3)
            plt.plot(X_Achse,Y_Achse4)
            plt.plot(X_Achse,Y_Achse5)
            plt.plot(X_Achse,Y_Achse6)
            plt.plot(X_Achse,Y_Achse7)
            plt.plot(X_Achse,Y_Achse8)
            plt.plot(X_Achse,Y_Achse9)
            plt.savefig('./Aufnahme.png')
            plt.show()
        elif int(port) == 1:
            plt.plot(X_Achse,Y_Achse1)
            plt.savefig('./Port1.png')
            plt.show()
        elif int(port) == 2:
            plt.plot(X_Achse,Y_Achse2)
            plt.savefig('./Port2.png')
            plt.show()
        elif int(port) == 3:
            plt.plot(X_Achse,Y_Achse3)
            plt.savefig('./Port3.png')
            plt.show()
        elif int(port) == 4:
            plt.plot(X_Achse,Y_Achse4)
            plt.savefig('./Port4.png')
            plt.show()
        elif int(port) == 5:
            plt.plot(X_Achse,Y_Achse5)
            plt.savefig('./Port5.png')
            plt.show()
        elif int(port) == 6:
            plt.plot(X_Achse,Y_Achse6)
            plt.savefig('./Port6.png')
            plt.show()
        elif int(port) == 7:
            plt.plot(X_Achse,Y_Achse7)
            plt.savefig('./Port7.png')
            plt.show()
        elif int(port) == 8:
            plt.plot(X_Achse,Y_Achse8)
            plt.savefig('./Port8.png')
            plt.show()
        elif int(port) == 9:
            plt.plot(X_Achse,Y_Achse9)
            plt.savefig('./Port9.png')
            plt.show()
        else:
            print('kein gültiger Port(1 bis 4)')
            
    def check_measure(read, port, dba):
        #check if given argument is digit (to read out measurements with special meassureID)
        Measure.read(read)
        if read.isdigit():
            Measure.read_DB(read, dba, port)
        #readout all measurements in database
        else:
            print("Measurenumber not avaible -> take all measurements")
            ida = "alle"
            Measure.read_DB(ida, dba, port)
    
    #write data from txt into database
    def db_w(dba):
        datei = open("%s/Aufnahme.txt" %state.read_savetxt(),"r")
        i = 0
        dataarray = []
        #go trough every line in txt and save to data
        for zeile in datei:
            data = []
            data.append(zeile[1:10])
            data.append(zeile[11:16])
            data.append(zeile[17:22])
            data.append(zeile[23:28])
            data.append(zeile[29:34])
            data.append(zeile[35:40])
            data.append(zeile[41:46])
            data.append(zeile[47:52])
            data.append(zeile[53:58])
            data.append(zeile[59:64])
            if int(data[0])%1000 == 0:
                print("in progress...")
            #write in database
            dba.write(float(data[0]), float(data[1]), float(data[2]), float(data[3]), float(data[4]), float(data[5]), float(data[6]), float(data[7]), float(data[8]), float(data[9]))#,float(data[2]), float(data[3]))...
        #commit to database
        dba.commit()
        datei.close()
    