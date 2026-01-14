🏗️ Floorplan Detector

An AI-powered binary image classification system that accurately detects whether an uploaded image is an architectural floor plan or not a floor plan.
Built using PyTorch, ResNet-18, and deployed with Streamlit, optimized for Windows 10 (CPU-only).

📌 Project Overview

The Floorplan Detector analyzes uploaded images and determines:

✅ YES – This is a Floor Plan

❌ NO – This is Not a Floor Plan

The system outputs:

Prediction result (YES / NO)

Confidence score (%)

Clear explanation of classification logic

This project solves the common issue where models incorrectly predict “floor plan” for every image by using balanced data, proper preprocessing, and correct binary training.

🧠 Model Details
Feature	Description
Architecture	ResNet-18 (CNN)
Task	Binary Image Classification
Classes	Floorplan / Not-Floorplan
Input Size	224 × 224 RGB
Framework	PyTorch
Deployment	Streamlit
Device	CPU (Windows 10 compatible)
📂 Dataset Structure

After preprocessing, the dataset must follow this structure:

processed_data/
├── train/
│   ├── floorplan/
│   └── not_floorplan/
├── val/
│   ├── floorplan/
│   └── not_floorplan/
└── test/
    ├── floorplan/
    └── not_floorplan/

📊 Data Split

80% Training

15% Validation

15% Testing

Both classes must be balanced to avoid prediction bias.

🔄 Data Preprocessing

Image resizing and normalization

Data augmentation for training:

Random rotation

Horizontal flip

Color jitter

Balanced sampling between classes

Run preprocessing:

py preprocess.py

🏋️ Model Training

Training includes:

Transfer learning with pretrained ResNet-18

Frozen early layers

Custom classification head

Cross-entropy loss

Learning rate scheduling

Run training:

py train.py


Outputs:

floorplan_model.pth

Training accuracy & loss curves

Confusion matrix

Classification report

🖥️ Streamlit Web App

The Streamlit app allows users to:

Upload an image (JPG / PNG)

Analyze the image

Get prediction + confidence score

Run the app:

streamlit run app.py

✅ Example Predictions
Input Image	Output
Architectural floor plan	✅ Floor Plan
Landscape photo	❌ Not a Floor Plan
Interior photo	❌ Not a Floor Plan
Blueprint drawing	✅ Floor Plan
❌ What is NOT a Floor Plan?

Regular photographs

People or portraits

Landscape images

3D renders

Street maps

🔧 Common Issues & Fixes

Problem: Model predicts “YES” for every image
Solution:

Ensure balanced dataset

Include strong negative examples

Use correct binary loss

Validate dataset structure

📈 Future Improvements

Add Masterplan & Gallery classification

Introduce unknown image rejection

Add Grad-CAM visualization

Improve performance with more negative samples