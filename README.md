# Quantum AI-Based Medical Image Forgery and Manipulation Detection

A college minor project that detects edited/manipulated Brain MRI scans (**Authentic** vs. **Forged**) using a **Hybrid Quantum-Classical Neural Network** paired with **Error Level Analysis (ELA)** and **Grad-CAM** heatmaps.

## How It Works (In Simple Words)
1. **Image Forensics (`src/dataset.py`):** Builds 3 clue layers per MRI scan — grayscale image, ELA ("UV light" compression map), and a Laplacian noise/edge map.
2. **Normal AI Eyes (`ResNet-18`):** Reads the 3 clue layers and shrinks what it sees into **4 numbers**.
3. **Quantum Judge (`PennyLane`):** Feeds those 4 numbers into a **4-qubit variational circuit** (`default.qubit` simulator) to help classify the scan as **Real** or **Fake**.
4. **Fair Comparison:** Compares a normal classical baseline head against the 4-qubit hybrid quantum head on the exact same leak-free test split.

## Dataset
* Clean Brain MRI scans from Kaggle (not uploaded to GitHub due to size).
* `src/data_prep.py` removes duplicates, splits clean scans first (70% train / 15% val / 15% test — **zero data leakage**), creates balanced **copy-move**, **splice**, and **inpainting removal** forgeries, and saves both classes at JPEG quality `92`.

## Quick Setup (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python test_setup.py
