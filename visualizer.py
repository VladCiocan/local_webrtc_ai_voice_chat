import sys
import numpy as np
import socket
from PyQt5 import QtWidgets
import pyqtgraph as pg

UDP_IP = "127.0.0.1"
UDP_PORT = 9999

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))
sock.setblocking(False)

class Visual(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("WebRTC Stream Visualizer")

        self.widget = pg.GraphicsLayoutWidget()
        self.setCentralWidget(self.widget)

        self.plot = self.widget.addPlot()
        self.curve = self.plot.plot()
        self.data = np.zeros(2048, dtype=np.float32)

        self.timer = pg.QtCore.QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(16)

    def update_plot(self):
        try:
            pkt, _ = sock.recvfrom(4096)
            x = np.frombuffer(pkt, dtype=np.int16).astype(np.float32)

            if x.size >= 2048:
                self.data = x[-2048:]
            else:
                self.data = np.concatenate([self.data[x.size:], x])

            self.curve.setData(self.data)
        except BlockingIOError:
            pass

app = QtWidgets.QApplication(sys.argv)
v = Visual()
v.show()
app.exec_()
