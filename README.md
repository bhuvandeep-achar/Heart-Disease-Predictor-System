Heart Disease Prediction Web App

This is a web application built using Streamlit that predicts the likelihood of heart disease using four machine learning models. Users can input data manually or upload a CSV file for bulk predictions.

 Features

- Single prediction by entering patient data through a form
- Bulk prediction using CSV file upload
- Displays accuracy of each model in a bar chart
- Allows downloading of predicted results as a CSV file


 Machine Learning Models Used

- Decision Tree
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

The models are pre-trained and loaded using `.pkl` files.

 Input Fields

- Age
- Sex (Male/Female)
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG Results
- Maximum Heart Rate Achieved
- Exercise-Induced Angina
- ST Depression (Oldpeak)
- Slope of the ST Segment

Model Accuracy (for reference)

Decision Tree: 80.97%
Logistic Regression: 86.41%
Random Forest: 88.04%
Support Vector Machine: 84.22%
