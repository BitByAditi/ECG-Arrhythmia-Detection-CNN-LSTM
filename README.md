# ECG Arrhythmia Detection using CNN-BiLSTM

A deep learning-based medical time-series analysis project built using PyTorch.

## Project Overview
This project detects different types of heart arrhythmias using ECG heartbeat signals.

The model combines:
- CNN for spatial feature extraction from PQRST waves
- Bidirectional LSTM for temporal rhythm learning
- Fully connected output layer for classification

## Dataset
MIT-BIH Arrhythmia Dataset  
87K+ heartbeat samples

## Model Architecture
- 3 CNN blocks
- BiLSTM layer
- Dense classification layer

## Final Performance
- Test Accuracy: **96.75%**
- Confusion Matrix generated
- Classification report included

## Tech Stack
- Python
- PyTorch
- Pandas
- Matplotlib
- Scikit-learn

## Files
- `dataset.py` → load + visualize ECG
- `model.py` → CNN + BiLSTM architecture
- `train.py` → training + evaluation
- `predict.py` → prediction on new ECG sample