# Heat Signature Zero Challenge 🌡️

**Platform:** ThinkOnward  
**Domain:** Physics-Informed Machine Learning, Inverse Problems, Optimization  
**Status:** Active  
**Deadline:** February 4, 2026

---

## 📖 Overview
**Heat Signature Zero** is a competition where physics meets intelligent optimization. The goal is to solve an inverse heat diffusion problem: identifying the hidden heat sources (location and intensity) that generated specific thermal patterns on a 2D plate.

Unlike traditional data science competitions, this challenge **discourages** static end-to-end ML models or brute-force grid searches. Instead, participants must leverage a provided **thermal simulation engine** as an active partner during the inference process.

## 🎯 Objective
Given distributed temperature time-series data from sensors on a 2D plate, infer the **parameters of the heat sources**:
1.  **Location:** $(x, y)$ coordinates.
2.  **Intensity:** Magnitude of the heat source.

## ⚙️ Methodology & Constraints
The core requirement is **Active Inference**.

* **Allowed:**
    * Bayesian Optimization.
    * Reinforcement Learning (RL).
    * Meta-learning.
    * Hybrid Physics-Informed models.
    * Using the simulator to iteratively refine predictions.
* **Disqualified (for Final Evaluation):**
    * Brute-force grid search.
    * Static ML models that do *not* use the simulation engine at inference time.

## 📊 Evaluation
Submissions are evaluated based on a composite metric balancing **Accuracy** and **Diversity**.

### 1. Scoring Metric
For each sample, the score $P$ is calculated as:
$$P = \frac{1}{N_{valid}} \sum^{N_{valid}} \frac{1}{1 + L_i} + \lambda \frac{N_{valid}}{N_{max}}$$

* **$L_i$ (Forward Loss):** RMSE between actual sensor temps and predicted temps (lower is better).
* **$N_{valid}$:** Number of distinct, valid source candidates found.
* **$\lambda$:** Weighting factor (0.3).

### 2. Final Round Evaluation (Top Teams)
* **70% - Holdout Data Performance:** Score on unseen data.
* **20% - Innovation:** Use of active simulation, smart optimization (RL/BayesOpt), and generalizability.
* **10% - Interpretability:** Quality of the Jupyter Notebook.

### 3. Compute Constraints
Final submissions must process the test dataset in **under 1 hour** on an AWS **G4dn.2xlarge** instance.

## 📅 Timeline
* **Launch:** December 10, 2025
* **Close:** February 4, 2026 (23:00 UTC)
* **Winners Announced:** February 19, 2026

## 🏆 Prizes
* **1st Place:** $10,000
* **2nd Place:** $6,000
* **3rd Place:** $3,500
* **Honorable Mention:** $500 (For innovative solutions)

## 🛠️ Tech Stack & Requirements
* **Language:** Python >= 3.10
* **Package Management:** `uv` (recommended) or `pip` (requirements.txt required).
* **Core Libraries:** `numpy`, `scipy`, plus your choice of ML/Opt libraries (e.g., `torch`, `optuna`, `botorch`).

## 🚀 Getting Started
1.  Clone this repository.
2.  Install dependencies: `pip install -r requirements.txt`.
3.  Explore the `starter_notebook.ipynb` to understand the simulation engine.
4.  Develop a strategy that integrates the simulator into the inference loop.

---
*Disclaimer: This repository is for personal tracking of the Heat Signature Zero challenge.*