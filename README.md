# 🐾 Predicting Pet Adoption Likelihood Using Decision Tree

A machine learning project that predicts whether a pet is **likely** or **unlikely** to be adopted, using a **Decision Tree Classifier** built with scikit-learn.

## 📋 Problem Statement

As a data scientist, the goal is to build and evaluate a classification model that predicts the likelihood of pet adoption based on various parameters such as age, breed, vaccination status, health condition, and adoption fee.

## 📊 Dataset

- **Source:** [Predict Pet Adoption Status Dataset](https://www.kaggle.com/datasets/rabieelkharoua/predict-pet-adoption-status-dataset) by Rabie El Kharoua
- **File:** `pet_adoption_data.csv`
- **Size:** 2,007 records × 13 features

### Features

| Feature | Description |
|---|---|
| `pet_id` | Unique identifier (dropped during preprocessing) |
| `pet_type` | Type of pet — Dog, Cat, Bird, Rabbit |
| `breed` | Specific breed of the pet |
| `age_months` | Age of the pet in months |
| `color` | Color of the pet |
| `size` | Size category — Small, Medium, Large |
| `weight_kg` | Weight in kilograms |
| `vaccinated` | 0 = Not vaccinated, 1 = Vaccinated |
| `health_condition` | 0 = Healthy, 1 = Medical condition |
| `timein_shelter_days` | Days spent in the shelter |
| `adoption_fee` | Fee charged for adoption (in dollars) |
| `previous_owner` | 0 = No previous owner, 1 = Had a previous owner |
| `adoption_likelihood` | **Target** — 0 = Unlikely, 1 = Likely |

## 🛠️ Project Pipeline

### 1. Data Preparation & Exploration
- Loaded and inspected the dataset (2,007 rows × 13 columns)
- Dropped the `pet_id` column (no predictive value)
- Visualized distributions: target variable, age, and adoption fee

### 2. Feature Engineering
- **Ordinal Encoding:** `size` → Small=1, Medium=2, Large=3
- **One-Hot Encoding:** `color`, `pet_type`, `breed` (with `drop_first=True`)
- **MinMax Scaling:** `weight_kg` → scaled to [0, 1]
- **Standard Scaling:** `adoption_fee` → centered around 0

### 3. Model Training
- Split data into 70% training / 30% testing (`random_state=42`)
- **Model 1:** Decision Tree with default parameters (Gini impurity)
- **Model 2:** Decision Tree with `criterion='entropy'`

### 4. Evaluation
- Accuracy score, classification report, and confusion matrix for both models

## 📈 Results

| Model | Criterion | Accuracy |
|---|---|---|
| Default Decision Tree | Gini | 86.07% |
| Tuned Decision Tree | Entropy | **87.40%** |

### Confusion Matrix (Entropy Model)

|  | Predicted: Unlikely | Predicted: Likely |
|---|---|---|
| **Actual: Unlikely** | 357 | 46 |
| **Actual: Likely** | 30 | 170 |

### Classification Report (Entropy Model)

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| 0 (Unlikely) | 0.92 | 0.89 | 0.90 |
| 1 (Likely) | 0.79 | 0.85 | 0.82 |

## 🔑 Key Insights

1. **Vaccination status** is the most important predictor of adoption likelihood (root node of the decision tree)
2. **Younger pets** (≤ 34.5 months) with reasonable fees are more likely to be adopted
3. Using **entropy** as the splitting criterion slightly outperformed the default Gini impurity
4. The model is better at predicting "Unlikely" (class 0) than "Likely" (class 1)

## 🧰 Tech Stack

- **Python 3.11**
- **pandas** — Data manipulation
- **numpy** — Numerical operations
- **scikit-learn** — Machine learning (Decision Tree, train/test split, metrics, preprocessing)
- **matplotlib** — Plotting
- **seaborn** — Heatmap visualization

## 🚀 How to Run

1. Clone this repository:
   ```bash
   git clone https://github.com/Yerrithathachoppa/Likelihood_of_pet_adoption_using_Decision_Tree.git
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```

3. Open and run the notebook:
   ```bash
   jupyter notebook assignment.ipynb
   ```

## 📁 Project Structure

```
├── assignment.ipynb          # Main project notebook
├── pet_adoption_data.csv     # Dataset
├── .gitignore                # Git ignore rules
└── README.md                 # This file
```

## 📝 License

This project is for educational purposes.

---

*Built as part of a Machine Learning classification assignment.*
