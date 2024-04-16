def readtxt(dba):
    #read database
    Data = dba.read(0)
    #save data from database
    nSeq = Data[0]
    data1 = Data[1]
    #data2 = Data[2]
    #data3 = Data[3]
    #data4 = Data[4]
    #data1un = Data[5]
    #data2un = Data[6]
    #data3un = Data[7]
    #data4un = Data[8]
    #open or create .txt File
    file = open("Aufnahme.txt",'a')
    #iterate trough nSeq and write data in file
    for i in range(0,len(nSeq)):
        file.write("%10s" %str(nSeq[i]))
        file.write(' ')
        file.write("%10s" %str(data1[i]))
        file.write(' ')
        #file.write("%10s" %str(data2[i]))
        #file.write(' ')
        #file.write("%10s" %str(data3[i]))
        #file.write(' ')
        #file.write("%10s" %str(data4[i]))
        #file.write('    ')
        #file.write("%10s" %str(data1un[i]))
        #file.write(' ')
        #file.write("%10s" %str(data2un[i]))
        #file.write(' ')
        #file.write("%10s" %str(data3un[i]))
        #file.write(' ')
        #file.write("%10s" %str(data4un[i]))
        file.write("\n")
    print("write in Aufnahme.txt done.")
    file.close()
