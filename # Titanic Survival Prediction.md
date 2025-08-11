Titanic Survival Prediction
Author: Arya Jadhav

## Project Overview
This project predicts the survival of passengers on the Titanic using machine learning.  
It uses Python, Pandas, and Scikit-learn to clean data, train a model, and make predictions.

## Dataset
- train.csv — Training dataset
- test.csv — Testing dataset
- gender_submission.csv — Sample submission file

## Steps Performed
1. Data cleaning (handling missing values, encoding categorical features)
2. Feature selection (Pclass, Sex, Age, SibSp, Parch, Fare, Embarked)
3. Model training (Random Forest Classifier)
4. Model validation (accuracy score)
5. Prediction on test data & CSV file creation

## How to Run
```bash
pip install pandas scikit-learn
python titanic_project.py
