import plux
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import style


class biosignalsplux(plux.MemoryDev):
    
    def __init__(self, address):
        plux.MemoryDev.__init__(address)
        self.time = 0
        self.frequency = 0
        self.file = open("Aufnahme.txt",'a')
        self.da1 = [0]*3000
        self.da2 = [0]*3000
        self.da3 = [0]*3000
        self.da4 = [0]*3000
        self.da5 = [0]*3000
        self.ref = [0]*3000
        self.sep = [0]*3000
        self.meta_plot = self.test_animate_init()
        
    def test(self, nseq):
        plt.ion()
        plt.subplot(321) 
        #plt.tight_layout
        plt.grid(True)
        plt.axis([nseq-1000, nseq+50, 0, 70000])
        plt.title("Channel_1 = ref")
        plt.plot(sep, ref, color="red")#, marker="o", markersize = 2, markerfacecolor="green")
        
        plt.subplot(322)
        #plt.tight_layout
        plt.grid(True)
        plt.title("Channel_2 = Hand_ECG")
        plt.axis([nseq-1000, nseq+50, 0, 70000])
        plt.plot(sep, da1, color="blue")#, marker="o", markersize = 2, markerfacecolor="green")
        
        plt.subplot(323)
        #plt.tight_layout
        plt.grid(True)
        plt.title("Channel_3 = acc_x")
        plt.axis([nseq-1000, nseq+50, 0, 70000])
        plt.plot(sep, da2, color="black")#, marker="o", markersize = 2, markerfacecolor="green")
        
        plt.subplot(324)
        #plt.tight_layout
        plt.grid(True)
        plt.title("Channel_4 = acc_y")
        plt.axis([nseq-1000, nseq+50, 0, 70000])
        plt.plot(sep, da3, color="black")#, marker="o", markersize = 2, markerfacecolor="green")
        
        plt.subplot(325)
        #plt.tight_layout
        plt.grid(True)
        plt.title("Channel_5 = acc_z")
        plt.axis([nseq-1000, nseq+50, 0, 70000])
        plt.plot(sep, da4, color="black")#, marker="o", markersize = 2, markerfacecolor="green")
        
        plt.subplot(326)
        #plt.tight_layout
        plt.grid(True)
        plt.title("Channel_6 = ppg")
        plt.axis([nseq-1000, nseq+50, min(da5)-50, max(da5)+50])
        plt.plot(sep, da5, color="green")#, marker="o", markersize = 2, markerfacecolor="green")
        
        plt.pause(0.0001)
        sep.clear()
        ref.clear()
        da1.clear()
        da2.clear()
        da3.clear()
        da4.clear()
        da5.clear()

    def test_animate_init(self):

        fig, ax = plt.subplots(3, 2, figsize=(8, 8))
        
        x = np.arange(0, 3000, 1)
        y = np.zeros(3000)

        (ln0,) = ax[0][0].plot(x, y, animated=True)
        (ln1,) = ax[1][0].plot(x, y, animated=True)
        (ln2,) = ax[2][0].plot(x, y, animated=True)
        (ln3,) = ax[0][1].plot(x, y, animated=True)
        (ln4,) = ax[1][1].plot(x, y, animated=True)
        (ln5,) = ax[2][1].plot(x, y, animated=True)

        ax[0][0].set_xticklabels([])
        ax[1][0].set_xticklabels([])
        ax[2][0].set_xticklabels([])
        ax[0][1].set_xticklabels([])
        ax[1][1].set_xticklabels([])
        ax[2][1].set_xticklabels([])
        
        ax[0][0].set_title("ref_ecg")
        ax[1][0].set_title("ecg")
        ax[2][0].set_title("acc_x")
        ax[0][1].set_title("acc_y")
        ax[1][1].set_title("acc_z")
        ax[2][1].set_title("ppg")
        
        ax[0][0].axis([0, 3000, -100, 66000])
        ax[1][0].axis([0, 3000, -100, 66000])
        ax[2][0].axis([0, 3000, -100, 66000])
        ax[0][1].axis([0, 3000, -100, 66000])
        ax[1][1].axis([0, 3000, -100, 66000])
        ax[2][1].axis([0, 3000, -100, 66000])

        plt.show(block=False)
        plt.pause(0.5)

        bg = fig.canvas.copy_from_bbox(fig.bbox)
        ax[0][0].draw_artist(ln0)
        ax[1][0].draw_artist(ln1)
        ax[2][0].draw_artist(ln2)
        ax[0][1].draw_artist(ln3)
        ax[1][1].draw_artist(ln4)
        ax[2][1].draw_artist(ln5)
        fig.canvas.blit(fig.bbox)

        return [bg, fig, ax, ln0, ln1, ln2, ln3, ln4, ln5]

    def test_animate(self, nseq):
        self.meta_plot[1].canvas.restore_region(self.meta_plot[0])
        self.meta_plot[3].set_ydata(self.ref)
        self.meta_plot[4].set_ydata(self.da1)
        self.meta_plot[5].set_ydata(self.da2)
        self.meta_plot[6].set_ydata(self.da3)
        self.meta_plot[7].set_ydata(self.da4)
        self.meta_plot[8].set_ydata(self.da5)
        self.meta_plot[2][0][0].draw_artist(self.meta_plot[3])
        self.meta_plot[2][1][0].draw_artist(self.meta_plot[4])
        self.meta_plot[2][2][0].draw_artist(self.meta_plot[5])
        self.meta_plot[2][0][1].draw_artist(self.meta_plot[6])
        self.meta_plot[2][1][1].draw_artist(self.meta_plot[7])
        self.meta_plot[2][2][1].draw_artist(self.meta_plot[8])
        self.meta_plot[1].canvas.blit(self.meta_plot[1].bbox)
        self.meta_plot[1].canvas.flush_events()

    #callback function for loop to write data 
    def onRawFrame(self, nseq, data):
        #write data into txt File
        #file = open("Aufnahme.txt",'a')
        self.file.write("%10s" %str(nseq))
        self.file.write(' ')
        self.file.write("%5s" %str(data[0]))
        self.file.write(' ')
        self.file.write("%5s" %str(data[1]))
        self.file.write(' ')
        self.file.write("%5s" %str(data[2]))
        self.file.write(' ')
        self.file.write("%5s" %str(data[3]))
        self.file.write(' ')
        self.file.write("%5s" %str(data[4]))
        self.file.write(' ')
        self.file.write("%5s" %str(data[5]))
        self.file.write("\n")
        #file.close()
        #return true if enough data is recorded
        if nseq / self.frequency > self.time:
            self.file.close()
            return True
        else:
            #print(nseq, data)
            
            self.ref.append(data[0])
            self.ref.pop(0)
            self.da1.append(data[1])
            self.da1.pop(0)
            self.da2.append(data[2])
            self.da2.pop(0)
            self.da3.append(data[3])
            self.da3.pop(0)
            self.da4.append(data[4])
            self.da4.pop(0)
            self.da5.append(data[5])
            self.da5.pop(0)
            self.sep.append(nseq)
            self.sep.pop(0)
            
            if nseq % 100 == 0:
                #print("test_animate()")
                self.test_animate(nseq)
                
            return False

    
    