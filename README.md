Rossmann Store Sales Prediction using XGBoost

Project Overview

This project focuses on predicting daily sales of Rossmann retail stores using Machine Learning techniques. The model analyzes historical sales data and various store-related factors to estimate future sales.

The project uses XGBoost Regression to learn patterns from historical data and predict store sales. A Streamlit web application is developed to provide an interactive interface for generating sales predictions.

Objectives

- Analyze historical retail sales data.
- Perform data cleaning and preprocessing.
- Identify important factors influencing store sales.
- Build and evaluate an XGBoost regression model.
- Develop an interactive sales prediction application using Streamlit.

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

Machine Learning Workflow

1. Dataset Loading
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Train-Test Splitting
6. XGBoost Model Building
7. Hyperparameter Tuning
8. Model Evaluation
9. Model Saving using Joblib
10. Streamlit Application Development

Model Performance

The final XGBoost model achieved the following evaluation results:

Evaluation Metric Score
MAE - 821.73
RMSE - 1161.97
R² Score - 0.8602

Performance Interpretation

- MAE: The model's average absolute prediction error is approximately 821.73 sales units.
- RMSE: The root mean squared error is 1161.97.
- R² Score: The model explains approximately 86.02% of the variance in the test data.

Streamlit Web Application

The project includes an interactive Streamlit application that allows users to enter store-related information and generate sales predictions using the trained XGBoost model.

Run the Application

Install the required dependencies:

pip install -r requirements.txt

Run Streamlit:

streamlit run sales.py

Project Structure

Rossmann-Store-Sales-Prediction/
│
├── Model.ipynb
├── sales.py
├── xgboost_model.pkl
├── requirements.txt
├── README.md
└── .gitignore

Future Improvements

- Experiment with additional Machine Learning and Deep Learning algorithms.
- Improve prediction accuracy through feature engineering and hyperparameter optimization.
- Deploy the application online.
- Add interactive sales visualization and analytics.

Conclusion

This project demonstrates the application of Machine Learning in retail sales forecasting. By using XGBoost Regression and Streamlit, it provides a practical approach to predicting store sales through historical data analysis.

Developed as a Machine Learning project using Python and XGBoost.