# End-to-End Credit Card Fraud Detection System (Frontend)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://end-to-end-credit-card-fraud-detectiongit-bsdzhd84kzbzpbzrkb4p.streamlit.app/)

This repository contains the frontend component of a complete, end-to-end machine learning system for detecting credit card fraud. Built with Streamlit, this user interface serves as the interactive portal to an XGBoost model (trained with SMOTE and selected via AUPRC) hosted via a separate FastAPI backend API.

**Live Application Link:** [https://end-to-end-credit-card-fraud-detectiongit-bsdzhd84kzbzpbzrkb4p.streamlit.app/](https://end-to-end-credit-card-fraud-detectiongit-bsdzhd84kzbzpbzrkb4p.streamlit.app/)

## Project Overview

The goal of this project is to provide a functional and intuitive tool for real-time and batch fraud detection under extreme class imbalance (0.167% fraud). The system uses a decoupled client-server architecture: this Streamlit frontend handles user interaction and visualization while communicating with a containerized FastAPI backend on Hugging Face Spaces for machine learning inference.

## Features

The application provides two primary modes of operation:

1. **Manual Entry (Single Transaction):**
   * An interactive form for testing a single transaction (`Time`, `V1`–`V28`, `Amount`).
   * Includes **1-click sample preset buttons** (*Load Sample Normal Transaction* and *Load Sample Fraud Transaction*) so reviewers can test immediately without manually typing 30 features.
   * Returns the real-time classification (`Normal` or `Fraudulent`) and fraud probability.

2. **Batch CSV Upload:**
   * Allows scanning multiple transactions at once via the backend's vectorized `/predict_batch` endpoint.
   * Includes a **1-click "Run Demo on Built-in Sample CSV"** button and a **"Download Sample CSV (`sample_transactions.csv`)"** button.
   * Outputs predictions, labels, and fraud probabilities with fraudulent rows highlighted.

## How to Test (Reviewer Guide)

You can test the live app directly without external files:

* **Single Transaction:** Open the **Manual Entry** tab, click **Load Sample Normal Transaction** or **Load Sample Fraud Transaction**, and click **Run Detection**.
* **Batch Prediction:** Open the **Batch CSV Upload** tab and click **Run Demo on Built-in Sample CSV (5 Rows)** (or download `sample_transactions.csv` and upload it).
  * `sample_transactions.csv` contains 5 real transactions from the Kaggle Credit Card Fraud dataset: **Rows 1–3 are Normal (`0`)** and **Rows 4–5 are Fraudulent (`1`)**.
* *(Note: If the free Hugging Face backend was asleep, click **Check Backend API Status** in the sidebar or wait 15–20 seconds and retry.)*

## System Architecture

* **Frontend (This Repository):**
  * **Framework:** Streamlit
  * **Deployment:** Streamlit Community Cloud
* **Backend (Separate Service):**
  * **Framework:** FastAPI (v1.1.0 with vectorized batch inference)
  * **Source Code:** [Backend GitHub Repository](https://github.com/amakzy/End-to-End-Credit-Card-Fraud-Detection-Backend)
  * **Live API Space:** [https://huggingface.co/spaces/Amakxy/credit_card_fraud_detection_api](https://huggingface.co/spaces/Amakxy/credit_card_fraud_detection_api)

## Local Setup and Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/amakzy/End-to-End-Credit-Card-Fraud-Detection.git
   cd End-to-End-Credit-Card-Fraud-Detection
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   *(The app connects directly to the hosted FastAPI backend on Hugging Face Spaces.)*
