import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import gradio as gr

DEVICE = torch.device("cpu")

# --------------------------------------------------------------------------
# Must match the architecture used during training exactly
# --------------------------------------------------------------------------
class RealLSTM(nn.Module):
    def __init__(self, n_features, n_classes, hidden=96, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden,
                             num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, n_classes))
    def forward(self, x):
        out, (h, c) = self.lstm(x)
        return self.fc(out[:, -1, :])

# --------------------------------------------------------------------------
# Load dataset, config, scaler, model (files must sit alongside this script
# in the Space repo)
# --------------------------------------------------------------------------
df = pd.read_csv("comma2k19 dataset with label.csv")

with open("final_config.pkl", "rb") as f:
    FINAL_CFG = pickle.load(f)

with open("final_scaler.pkl", "rb") as f:
    scaler_final = pickle.load(f)

FEATURE_COLS = [
    "Speed", "Steering_Angle", "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR",
    "Wheel_Speed_Mean", "Wheel_Speed_Std",
    "Accel_X", "Accel_Y", "Accel_Z", "Accel_Mag",
    "Gyro_X", "Gyro_Y", "Gyro_Z", "Gyro_Mag",
    "Magnetometer_X", "Magnetometer_Y", "Magnetometer_Z", "Mag_Mag",
    "Roll", "Pitch", "Yaw", "RPY_Average",
]

# Re-derive engineered features (same as training)
mag_cols = ["Magnetometer_X", "Magnetometer_Y", "Magnetometer_Z"]
df[mag_cols] = df[mag_cols].fillna(df[mag_cols].median())
wheel_cols = ["Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"]
df["Wheel_Speed_Mean"] = df[wheel_cols].mean(axis=1)
df["Wheel_Speed_Std"] = df[wheel_cols].std(axis=1)
df["Accel_Mag"] = np.sqrt(df.Accel_X**2 + df.Accel_Y**2 + df.Accel_Z**2)
df["Gyro_Mag"] = np.sqrt(df.Gyro_X**2 + df.Gyro_Y**2 + df.Gyro_Z**2)
df["Mag_Mag"] = np.sqrt(df.Magnetometer_X**2 + df.Magnetometer_Y**2 + df.Magnetometer_Z**2)

n_features = len(FEATURE_COLS)
final_model = RealLSTM(n_features=n_features, n_classes=3, hidden=FINAL_CFG.get("hidden", 96),
                        num_layers=FINAL_CFG.get("layers", 1))
final_model.load_state_dict(torch.load("final_lstm_model.pt", map_location=DEVICE))
final_model.eval()

WINDOW = FINAL_CFG.get("window", 15)

behavior_labels = {0: "Class 0 (Rare/Aggressive)", 1: "Class 1 (Moderate)", 2: "Class 2 (Normal/Safe)"}

# Only offer segments long enough for a full window
seg_sizes = df.groupby("Segment_ID").size()
valid_segments = sorted(seg_sizes[seg_sizes >= WINDOW].index.tolist())

def predict_from_segment_window(segment_choice, start_index):
    seg_df = df[df["Segment_ID"] == segment_choice].sort_values("Timestamp").reset_index(drop=True)
    start_index = int(start_index)
    window = seg_df[FEATURE_COLS].values[start_index:start_index + WINDOW].astype(np.float32)

    if len(window) < WINDOW:
        return "Window too short — pick a lower start index", {}

    true_label = int(seg_df["Behavior"].values[start_index + WINDOW - 1])
    window_scaled = scaler_final.transform(window).astype(np.float32)
    x_tensor = torch.from_numpy(window_scaled).unsqueeze(0)

    with torch.no_grad():
        out = final_model(x_tensor)
        probs = torch.softmax(out, dim=1).numpy()[0]
        pred_class = int(np.argmax(probs))

    result = f"Predicted: {behavior_labels[pred_class]}  |  True label: Class {true_label}"
    confidence = {behavior_labels[i]: float(probs[i]) for i in range(3)}
    return result, confidence

demo = gr.Interface(
    fn=predict_from_segment_window,
    inputs=[
        gr.Dropdown(choices=valid_segments, label="Select a real drive segment", value=valid_segments[0]),
        gr.Slider(minimum=0, maximum=500, step=1, value=0, label=f"Start frame index (window of {WINDOW} frames from here)")
    ],
    outputs=[gr.Textbox(label="Prediction vs Ground Truth"), gr.Label(label="Confidence")],
    title="Driver Behavior Classification — Sensor Fusion + Sequence LSTM",
    description="Final-year project demo. Pick a real recorded drive and a starting point — the model reads consecutive sensor-fusion frames (GPS, IMU, wheel speed, magnetometer) and predicts driver behavior at that moment."
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"Starting Gradio on 0.0.0.0:{port}")
    demo.launch(server_name="0.0.0.0", server_port=port, show_error=True)
