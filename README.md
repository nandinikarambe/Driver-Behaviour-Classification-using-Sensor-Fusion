# 🚗 Driver Behaviour Classification Using Sensor Fusion

<p align="center">
  <b>Deep Learning | Sensor Fusion | LSTM | Python | Gradio</b>
</p>

<p align="center">
  <a href="https://driver-behaviour-classification-using-nmt7.onrender.com">
    <b>🚀 OPEN LIVE APPLICATION</b>
  </a>
</p>

## 🌐 Live Application

Try the deployed Driver Behaviour Classification application:

**[Click Here to Open Live Application](https://driver-behaviour-classification-using-nmt7.onrender.com)**

The application is hosted on Render. Free hosting services may take some time to wake up after periods of inactivity.

---

## 📌 Project Overview

Driver Behaviour Classification Using Sensor Fusion is a machine learning and deep learning project that analyzes vehicle sensor data to classify driving behaviour into three categories:

- **Aggressive / Rare Behaviour**
- **Moderate Behaviour**
- **Normal / Safe Behaviour**

The project uses vehicle telemetry and sensor measurements such as speed, steering angle, wheel speeds, accelerometer, gyroscope, magnetometer, and vehicle orientation data.

A sequence-based Long Short-Term Memory (LSTM) network is developed to learn temporal patterns in driving behaviour.

## 🎯 Project Objectives

- Analyze vehicle sensor and telemetry data.
- Perform data preprocessing and feature engineering.
- Compare different machine learning and deep learning architectures.
- Develop an LSTM-based sequence classification model.
- Evaluate model performance using accuracy, precision, recall and F1-score.
- Build an interactive dashboard for exploring predictions.

## 📊 Dataset Information

The project uses a labelled Comma2k19-derived dataset.

| Dataset detail | Value |
|---|---:|
| Total records | 2,986 |
| Total columns | 27 |
| Driving segments | 22 |
| Engineered model features | 24 |
| Behaviour classes | 3 |

### Sensor Features

- Vehicle speed and steering angle
- Four wheel-speed measurements
- Accelerometer (X, Y, Z)
- Gyroscope (X, Y, Z)
- Magnetometer (X, Y, Z)
- Roll, Pitch and Yaw
- Derived sensor magnitude and wheel-speed features

## ⚙️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- PyTorch
- Gradio
- Plotly
- Google Colab

## 🧠 Model Development

The following architectures were evaluated:

1. Multi-Layer Perceptron (MLP)
2. 1D Convolutional Neural Network
3. Long Short-Term Memory (LSTM)
4. Gated Recurrent Unit (GRU)
5. Bidirectional LSTM
6. CNN-LSTM Hybrid

### Final Model: LSTM

The final sequence-based LSTM configuration uses:

| Parameter | Value |
|---|---|
| Sequence window | 15 frames |
| Hidden size | 96 |
| LSTM layers | 1 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | Weighted Cross Entropy |

The model uses consecutive sensor observations to learn temporal driving patterns.

## 📈 Final Model Performance

**Final LSTM results on the held-out test sequences:**

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 89.18% |
| Macro F1-score | 84.38% |
| Weighted F1-score | 89.44% |

### Class-wise F1-score

| Behaviour Class | F1-score |
|---|---:|
| Rare / Aggressive | 75.00% |
| Moderate | 80.40% |
| Normal / Safe | 97.70% |

The model was evaluated using a held-out driving-segment split. These results represent the notebook's final sequence-model evaluation, not a guarantee of performance on unseen vehicles or real-world driving conditions.

## 📊 Model Evaluation

The project includes:

- Confusion matrix
- Classification report
- Accuracy evaluation
- Macro F1-score
- Model comparison
- Training loss analysis
- Validation performance analysis

## 🖥️ Interactive Dashboard

An interactive Gradio dashboard was developed to explore driver behaviour predictions using the trained LSTM model and preprocessing pipeline.

### 🚀 Try the Application

**[OPEN LIVE DRIVER BEHAVIOUR CLASSIFICATION APP](https://driver-behaviour-classification-using-nmt7.onrender.com)**

The application provides an interface for selecting driving segments and generating behaviour predictions.

## 📁 Repository Structure

```text
Driver-Behaviour-Classification-using-Sensor-Fusion/
│
├── app.py
├── README.md
├── requirements.txt
│
├── comma2k19 dataset with label.csv
├── final_lstm_model.pt
├── final_scaler.pkl
├── final_config.pkl
│
├── Driver_Behaviour_Classification.ipynb.ipynb
│
└── screenshots/
```

## 🚀 How to Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/nandinikarambe/Driver-Behaviour-Classification-using-Sensor-Fusion.git
```

### 2. Open the project folder

```bash
cd Driver-Behaviour-Classification-using-Sensor-Fusion
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

### 5. Open the local application

Open the Gradio URL displayed in your terminal, usually:

```text
http://127.0.0.1:7860
```

## 🔮 Future Improvements

- Improve generalization across different driving sessions.
- Evaluate the model on more diverse driving data.
- Improve recognition of underrepresented behaviour classes.
- Explore real-time vehicle sensor integration.
- Improve prediction reliability.
- Extend deployment capabilities.

## 👩‍💻 Developed By

**Nandini Karambe**

B.Tech – Computer Science Engineering (Data Science)

St. Vincent Pallotti College of Engineering and Technology, Nagpur.

**GitHub:** [Nandini Karambe](https://github.com/nandinikarambe)

## 🎥 Project Demonstration

Watch the complete demonstration of our Driver Behaviour Classification using Sensor Fusion project.

[▶ Watch Project Demo on Google Drive](https://drive.google.com/file/d/18nYiarAlgGbkjncSwNWs_QCcvChqUFw0/view?usp=sharing)

---

⭐ If you find this project interesting, feel free to explore the repository!

**Live Demo:** https://driver-behaviour-classification-using-nmt7.onrender.com
