# 📩 Message Intelligence System

**Supervised Learning | Spam and Legitimate Message Classification**

## 🎯 Project Objective
The Message Intelligence System is a machine-learning classification project that identifies whether an incoming digital message is **Spam (1)** or **Legitimate (0)**. It uses message text, message statistics and sender-behaviour information to support automatic message screening.

## 📂 Dataset
The project uses `Dataset/Message_Intelligence_Dataset_5200.xlsx`, containing 5,200 records and 16 columns. The target column is `spam_label`.

Main input features include:
- Message text, message length and word count
- Number of URLs, digits and special characters
- Spam and legitimate keyword scores
- Sender activity, account age and recent message count
- Hour of day and day of week

## 🧪 Project Workflow
1. **Part A – Probability & Conceptual Foundation:** Conditional probability, Bayes' Theorem and the working principles of KNN, SVM and Naive Bayes.
2. **Part B – Dataset Understanding & Preparation:** Inspect the dataset, handle missing values, apply TF-IDF to text, scale numeric features and split the data.
3. **Part C – KNN Classifier:** Compare different K values and distance metrics.
4. **Part D – SVM Classifier:** Train Linear and RBF kernel models and compare their decision boundaries.
5. **Part E – Naive Bayes:** Train a probabilistic classifier and demonstrate Bayes' Theorem with a URL-based example.
6. **Part F – Model Evaluation:** Compare Accuracy, Precision, Recall, F1 Score and ROC-AUC, and inspect the confusion matrix.
7. **Part G – Final Analysis:** Discuss model strengths, weaknesses and deployment considerations.
8. **Part H – Streamlit App:** Enter message details and receive a spam/legitimate prediction.

## 🤖 Models Used
- K-Nearest Neighbors (KNN)
- Support Vector Machine (Linear Kernel)
- Support Vector Machine (RBF Kernel)
- Multinomial Naive Bayes

Text is converted into numerical features using TF-IDF. Numeric features are imputed and scaled inside the model pipeline.

## 📊 Evaluation
The notebook creates a model comparison table and confusion matrix. The generated results are stored in `outputs/`.

**Important:** The initial test results on this supplied dataset are exceptionally high. This may reflect strong dataset-specific patterns. Before real-world use, check for duplicate records and feature leakage, and validate on a separate, newer dataset. Do not assume these scores will generalize to all incoming messages.

## ▶️ How to Run
1. Extract the project folder.
2. Open a terminal in the `Message_Intelligence_System` folder.
3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Open the notebook:

   ```bash
   jupyter notebook Message_Intelligence_System.ipynb
   ```

5. Run the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## 📁 Project Structure
```text
Message_Intelligence_System/
├── Dataset/
│   └── Message_Intelligence_Dataset_5200.xlsx
├── Message_Intelligence_System.ipynb
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── best_model.pkl
│   └── model_metadata.pkl
├── outputs/
│   ├── model_comparison.csv
│   ├── knn_experiments.csv
│   ├── model_comparison.png
│   └── confusion_matrix.png
└── Theory/
    └── Project_Assignment.docx
```

## ✅ Conclusion
This project demonstrates how distance-based, margin-based and probability-based classifiers can be applied to message classification. It combines text processing, sender-related features, model comparison and a simple Streamlit interface in one project.

---
**Project:** Message Intelligence System  
**Domain:** Machine Learning / Supervised Learning  
