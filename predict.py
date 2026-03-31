import torch
import pandas as pd
from model import CNNLSTM

# Load saved model
model = CNNLSTM()
model.load_state_dict(torch.load("models/ecg_cnn_lstm_model.pth"))
model.eval()

# Load one sample from test dataset
test_df = pd.read_csv("data/mitbih_test.csv", header=None)

sample = test_df.iloc[0, :-1].values
actual_label = test_df.iloc[0, -1]

sample_tensor = torch.tensor(sample, dtype=torch.float32).unsqueeze(0)

# Prediction
with torch.no_grad():
    output = model(sample_tensor)
    predicted_class = torch.argmax(output, dim=1).item()

print(f"Actual Label: {actual_label}")
print(f"Predicted Label: {predicted_class}")