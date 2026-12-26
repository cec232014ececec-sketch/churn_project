# Customer Churn Prediction

## 1. Project Overview
This project predicts customer churn using Machine Learning techniques to help identify customers who are likely to leave a service. It analyzes customer data and provides insights that can help businesses improve customer retention and reduce customer loss.

## 2. Objective
To analyze customer data and build a Machine Learning model that predicts customer churn and helps businesses identify customers who are at risk of leaving their services.

## 3. Technologies Used
The following technologies and libraries were used in this project:

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## 4. Machine Learning Models
Three Machine Learning classification models were implemented and evaluated:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

## 5. Best Model Performance

After evaluating all three models, **Logistic Regression** achieved the best performance.

| Evaluation Metric | Score |
|---|---:|
| Best Model | Logistic Regression |
| ROC AUC Score | 0.807 |
| PR AUC Score | 0.5882 |
| Optimal Threshold | 0.4621 |

These evaluation metrics help measure the model's ability to identify customers who are likely to churn.

## 6. Project Structure

Customer-Churn-Prediction/
│
├── data/
│   └── dataset.csv
│
├── models/
│   └── trained_model
│
├── reports/
│   └── evaluation_reports
│
├── src/
│   └── Python source code
│
├── app.py
│   └── Application file
│
├── requirements.txt
│   └── Project dependencies
│
└── README.md
```

## 7. Conclusion

This project demonstrates the use of Machine Learning for customer churn prediction and customer retention analysis. By identifying customers who are likely to leave a service, businesses can take proactive steps to improve customer satisfaction, strengthen customer relationships, and reduce churn.
**Domain:** Machine Learning | Data Science  
**Best Performing Model:** Logistic Regression
