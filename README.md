# Breast Cancer Detection — Neural Network Classifier

A binary neural network classifier built with TensorFlow to detect 
malignant vs. benign breast tumors.

## Dataset
- **Source**: Wisconsin Breast Cancer Dataset
- **Size**: 569 samples, 30 numerical features
- **Labels**: Malignant (M) / Benign (B)
- **Class distribution**: 357 benign, 212 malignant

## Model Architecture
- Input layer (30 features)
- Dense layers with Leaky ReLU activations
- Dropout regularization
- Sigmoid output (binary classification)

Multiple architectures were tested via a reusable `ModelFactory` class:
| Hidden Layers | Units |
|---|---|
| 2 layers | 32 / 64 |
| 2 layers | 64 / 128 |
| 3 layers | 128 / 256 / 512 |

## Key Features
- Reusable `ModelFactory` class for training and comparing architectures
- Class-weight balancing to handle imbalanced data
- GPU-accelerated training (NVIDIA RTX 3060)
- Model saved in `.keras` format for deployment

## Results
- **Test Accuracy**: up to 95.92%

## Tech Stack
- Python
- TensorFlow / Keras
- Scikit-Learn
- Pandas
- NumPy
- Matplotlib
