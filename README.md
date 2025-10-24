# Deep Learning Regression Model: IT Performance Score Prediction

## Overview
This project demonstrates an end-to-end deep learning regression pipeline using TensorFlow and Keras to predict IT system performance scores based on synthetic metrics. It reflects a transition from classical machine learning to scalable deep learning, showcasing model design, training, evaluation, and deployment readiness.

## Problem Statement
Modern IT systems generate telemetry data across CPU usage, memory load, latency, and throughput. Predicting performance scores from these metrics enables proactive scaling, anomaly detection, and SLA optimization. This model simulates such a capability using synthetic data.

## Data Generation
- Samples: 1000 synthetic records
- Features: `cpu_usage`, `memory_usage`, `latency`, `load`
- Target formula:  
  `performance_score = 0.3*cpu + 0.2*memory - 0.4*latency + 0.1*load + noise`
- Noise: Gaussian (mean = 0, std = 0.1)

## Model Architecture
- Input: 4 features
- Layers:
  - `Dense(64, activation="relu")`
  - `Dense(32, activation="relu")`
  - `Dense(1)` — output layer with no activation
- Loss Function: Mean Squared Error (MSE)
- Optimizer: Adam (learning rate = 0.001)

## Training Summary
- Epochs: 20
- Batch size: 64
- RMSE reduced from 2.26 to 0.11
- Final prediction example: `[[1.9505382]]`
- Model saved in `.keras` format

## Technical Highlights
- TensorFlow and Keras for model development
- `tf.data` pipeline for efficient training
- Matplotlib used for training loss visualization
- Model ready for deployment and fine-tuning

## Why Deep Learning
While scikit-learn supports regression, this project required:
- Custom architecture with non-linear activations
- Epoch-based training with dynamic data flow
- GPU acceleration and deployment flexibility
- Continuous learning behavior through backpropagation

## Author
Nikhil Raman K — Data scientist with domain expertise in lifesciences, precision-iot,  agri-tech, and,  ML now building scalable deep learning systems. This project reflects a commitment to technical rigor, emotional resilience, and production-grade model building.
