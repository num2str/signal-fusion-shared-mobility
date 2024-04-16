import sqlite3

class DB:
    #method to connect to database
    def __init__(self):
        self.conn = sqlite3.connect('DB.db')
        self.c = self.conn.cursor()
    #create table in database with autoincreament id, all Channel scaled between -1 and 1, all Channel unscaled, messID which is unique for every measurement, nSeq    
    def create_table(self):
        self.c.execute("CREATE TABLE IF NOT EXISTS data(id INTEGER PRIMARY KEY AUTOINCREMENT, Channel1 DOUBLE,Channel2 DOUBLE, Channel3 DOUBLE,Channel4 DOUBLE, messID INT, nSeq DOUBLE)")#, Channel2 DOUBLE, Channel3 DOUBLE, Channel4 DOUBLE,  
    
    #method to auto delete database if maximum is reached -> potentiell nicht nötig, evtl sogar ungünstig
    def deleteWerte(self):
        max = 1000000000
        self.c.execute("SELECT COUNT(id) FROM data")
        count = self.c.fetchone()[0]
        if count > max:
            self.c.execute("DELETE FROM data")
    
    #method to get max id from database
    def getMaxSeqMesswert(self):
        self.c.execute("SELECT MAX(id) FROM data ")
        maxID = self.c.fetchone()[0]
        if maxID is None:
            maxID = 0
        return maxID
    
    #method to get max messID from database
    def getMessID(self):
        self.c.execute("SELECT MAX(messID) FROM data")
        messID = self.c.fetchone()[0]
        if messID is None:
            messID = 0
        return messID
    
    #unnötige Methode -> noch ändern
    def getlastmaxID(self):
        return(self.getMaxSeqMesswert())
    
    #method to fill the messID for all data from this measurement 
    def addMessID(self, startID):
        messID = self.getMessID() + 1
        self.c.execute("UPDATE data SET messID = %d WHERE id > %d" %(messID, startID)) 
        self.conn.commit()
    
    #method to write data in database
    def write(self,value0, value1, value2, value3, value4):#, value2, value3, value4):
        #calc values to range from -1 to 1 for 16 bit
        #value1s = (value1-65536/2)/(65536/2)
        #value2s = (value2-65536/2)/(65536/2)
        #value3s = (value3-65536/2)/(65536/2)
        #value4s = (value4-65536/2)/(65536/2)
        self.c.execute("INSERT INTO data (nSeq,Channel1,Channel2,Channel3, Channel4) VALUES (%f,%f,%f,%f,%f)" %(value0, value1, value2, value3, value4))#,Channel2,Channel3,Channel4 , value2, value3, value4 ,%f,%f,%f
        
    def commit(self):
        self.conn.commit()
    
    #method to read all data which is save in the database -> eigentlich unnötig nur um evtl messID zu finden -> Bessere alternative möglichkeit datetime in database zu sepcihern und abrufbar machen  
    def readall(self):
        ausgabe1 = [ausgaben[0] for ausgaben in self.c.execute("SELECT id FROM data ORDER BY id")]
        ausgabe2 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel1 FROM data ORDER BY id")]
        ausgabe3 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel2 FROM data ORDER BY id")]
        ausgabe4 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel3 FROM data ORDER BY id")]
        ausgabe5 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel4 FROM data ORDER BY id")]
        ausgabe = [ausgabe1, ausgabe2, ausgabe3, ausgabe4, ausgabe5]#, ausgabe3, ausgabe4, ausgabe5]
        self.conn.commit()
        return ausgabe
    
    #method to read data with a messID given as input 
    def read(self, mess):
        messID = int(mess)
        maxID = self.getMessID()
        #if given messID not exit or its zero than use newest measure 
        if int(mess) > maxID or int(mess) == 0:
            messID = maxID
            if int(mess) != 0:
                print("ACHTUNG: Messnummer nicht verfügbar, wähle aktuellste")
        ausgabe1 = [ausgaben[0] for ausgaben in self.c.execute("SELECT nSeq FROM data WHERE messID = %d ORDER BY id" %messID)]
        ausgabe2 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel1 FROM data WHERE messID = %d ORDER BY id" %messID)]
        ausgabe3 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel2 FROM data WHERE messID = %d ORDER BY id" %messID)]
        ausgabe4 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel3 FROM data WHERE messID = %d ORDER BY id" %messID)]
        ausgabe5 = [ausgaben[0] for ausgaben in self.c.execute("SELECT Channel4 FROM data WHERE messID = %d ORDER BY id" %messID)]
        ausgabe = [ausgabe1, ausgabe2, ausgabe3, ausgabe4, ausgabe5]#, ausgabe3, ausgabe4, ausgabe5]
        self.conn.commit()
        return ausgabe
    
        