# 🌸 ANN Mini Project — Iris Flower Classification

Classifying iris flowers into **Setosa, Versicolor and Virginica** from four measurements, comparing a single-layer **Perceptron** with a small **Artificial Neural Network (ANN)**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ishitbarman/ANN-Mini-Project/blob/main/iris.ipynb)

## Overview

The classic Iris dataset (150 samples, 4 features: sepal length/width, petal length/width) is used to show how a multi-layer network improves on a linear perceptron.

**Pipeline**
1. Exploratory analysis with a Seaborn pairplot
2. Label encoding of the target and a stratified 80/20 train/test split
3. Feature scaling with `StandardScaler`
4. **Baseline:** scikit-learn `Perceptron`
5. **ANN:** Keras `Sequential` model — `Dense(16, relu) → Dense(8, relu) → Dense(3, softmax)`, trained for 100 epochs with Adam and categorical cross-entropy
6. Training/validation accuracy curves

## Results

| Model | Test Accuracy |
|---|---|
| Perceptron (scikit-learn) | 90.0% |
| ANN (Keras, 2 hidden layers) | **96.7%** |

The perceptron struggles to separate Versicolor from Virginica (the two classes that are not linearly separable); the hidden layers of the ANN fix most of those errors.

## Tech Stack

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · Seaborn

## Project Structure

```
├── iris.ipynb   # Full notebook: EDA, perceptron, ANN, plots
└── iris.csv     # Iris dataset
```

## Run It

**Easiest:** click the *Open in Colab* badge above.

**Locally:**
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook iris.ipynb
```
