# AI Integrated Signal Analysis for Distributed Fibre Optics Sensing

**Course Mini Project** — B.Tech CSE (AI & ML), Srinivasa Ramanujan Institute of Technology

**Team:** NAVYA SREE K (264G133100) · PUJITHA UA (264G133117) · SAI KURPA M (264G133132)
**Guide: ** DR.J. GURUSIDDAPPA

## About
This project develops an AI-integrated pipeline for automatic vibration event classification in Distributed Acoustic Sensing (DAS). Five event classes were simulated at 1,000 Hz. 14 time- and frequency-domain features were extracted for Random Forest and SVM, while a CNN was trained on spectrogram images.

## Results
- All models: **100% accuracy** on clean test data
- At −5 dB SNR: **CNN 85.3%**, SVM 78.0%, Random Forest 59.3%

## Requirements
Python 3.10, NumPy, SciPy, scikit-learn, TensorFlow/Keras, Matplotlib, Seaborn

## How to Run
Run `das_ai_signal_analysis.py` in Google Colab or locally. The script generates the simulated data, trains the models, and saves the result figures in the `results/` folder.
Scroll down and click "Commit changes".
