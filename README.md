#  **Real-Time Audio Intelligence System**

## Overview
A real-time audio classification system that processes live microphone input and detects sound events such as speech, clapping, and background noise.

## Features
- Real-time audio streaming
- Signal processing using Mel spectrograms
- CNN-based audio classification
- Low-latency inference pipeline
- CLI-based execution

## Tech Stack
- Python
- PyTorch
- Librosa
- SoundDevice

## How It Works
Mic Input → Audio Buffer → Mel Spectrogram → CNN → Prediction

## Run
```bash
python run.py
