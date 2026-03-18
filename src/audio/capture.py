import sounddevice as sd

class AudioStream:
    def __init__(self, samplerate=16000, channels=1, chunk_size=2048, device=None):
        self.samplerate = samplerate
        self.channels = channels
        self.chunk_size = chunk_size
        self.device = device
        self.stream = None

    def start(self, callback):
        self.stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            blocksize=self.chunk_size,
            callback=callback,
            device=self.device
        )
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()