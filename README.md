Loan Prediction using Support Vector Machine (SVM)

This project implements a machine learning pipeline to predict loan approval status using a combination of data preprocessing, exploratory analysis, feature engineering, and a Support Vector Machine (SVM) classifier. The goal is to accurately classify whether a loan will be approved based on applicant information.

Key Steps and Workflow:

Data Collection and Overview:
Loaded the dataset (Loan_prediction.csv) into a Pandas DataFrame with 614 records and 13 features including applicant income, co-applicant income, loan amount, education, marital status, credit history, and property area.
Performed initial inspection using .head(), .shape(), and .describe() to understand distributions and key statistics.

Handling Missing Values:
Identified missing values in Gender, Married, Dependents, Self_Employed, LoanAmount, Loan_Amount_Term, and Credit_History.
Dropped rows with missing values to simplify preprocessing, resulting in a clean dataset with 480 records.

Data Cleaning and Feature Engineering:
Converted categorical columns into numerical values for model compatibility:
Loan_Status → 0 (No), 1 (Yes)
Gender, Married, Self_Employed, Education, Property_Area encoded as integers
Replaced Dependents value '3+' with 4 for consistency.


Exploratory Data Analysis (EDA):
Visualized the relationships between categorical features and loan status using Seaborn countplots:
Education vs. Loan_Status
Married vs. Loan_Status
Gained insights into how applicant characteristics affect loan approval probability.


Data Preparation:
Separated features (X) and target (Y) by dropping Loan_ID and Loan_Status.
Performed a train-test split (90% train, 10% test) with stratification to maintain class balance.


Model Training:
Implemented a Support Vector Machine (SVM) with a linear kernel.
Trained the model on the training data (X_train, Y_train).
Model Evaluation:
Predicted on training and test sets to evaluate accuracy.
Achieved ~79.8% accuracy on training data and ~83.3% accuracy on test data, demonstrating good generalization.

Technologies Used:

Python: Pandas, NumPy, Matplotlib, Seaborn
Machine Learning: scikit-learn (SVM, train-test split, accuracy score)

Key Takeaways:

Built a complete machine learning workflow from raw data to model evaluation.
Gained hands-on experience in data preprocessing, feature encoding, exploratory analysis, and supervised learning.
Demonstrated practical skills in handling real-world tabular datasets and building predictive models for business applications.
