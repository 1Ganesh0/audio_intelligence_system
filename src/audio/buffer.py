import numpy as np

class AudioBuffer:
    def __init__(self, max_size):
        self.max_size = max_size
        self.buffer = np.zeros(max_size)

    def update(self, new_data):
        length = len(new_data)
        
        self.buffer = np.roll(self.buffer, -length)
        
        self.buffer[-length:] = new_data

    def get(self):
        return self.buffer