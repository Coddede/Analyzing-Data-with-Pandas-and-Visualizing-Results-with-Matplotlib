# data_analysis_script.py

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set up matplotlib for inline plotting (if running in Jupyter, this helps)
%matplotlib inline

# Step 1: Load the dataset
# Using the Titanic dataset from a public URL (CSV format)
url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
df = pd.read_csv(url)

# Step 2: Display the first few rows to inspect the data
print("First few rows of the dataset:")
print(df.head())

# Step 3: Explore the structure of the dataset
print("\nDataset information (data types and non-null counts):")
print(df.info())

print("\nSummary statistics for numerical columns:")
print(df.describe())

# Check for missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# Step 4: Clean the dataset
# Handling missing values:
# - Age: Fill with mean
# - Embarked: Fill with mode (most frequent)
# - Cabin: Drop the column as it has too many missing values (687 out of 891)
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)

# Verify cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Step 5: Basic data analysis
# Group by survival and calculate mean age, fare, etc.
survival_stats = df.groupby('Survived').agg({
    'Age': 'mean',
    'Fare': 'mean',
    'SibSp': 'mean',
    'Parch': 'mean'
})
print("\nBasic statistics by survival:")
print(survival_stats)

# Survival rate by gender
gender_survival = df.groupby('Sex')['Survived'].mean()
print("\nSurvival rate by gender:")
print(gender_survival)

# Survival rate by class
class_survival = df.groupby('Pclass')['Survived'].mean()
print("\nSurvival rate by class:")
print(class_survival)

# Step 6: Visualizations
# Set style
sns.set_style("whitegrid")

# Histogram of Age
plt.figure(figsize=(10, 6))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title('Distribution of Age')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()

# Bar plot of survival by gender
plt.figure(figsize=(8, 5))
sns.barplot(x='Sex', y='Survived', data=df)
plt.title('Survival Rate by Gender')
plt.ylabel('Survival Rate')
plt.show()

# Bar plot of survival by class
plt.figure(figsize=(8, 5))
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title('Survival Rate by Passenger Class')
plt.ylabel('Survival Rate')
plt.show()

# Scatter plot of Age vs Fare, colored by Survival
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Age', y='Fare', hue='Survived', data=df)
plt.title('Age vs Fare by Survival')
plt.show()

# Step 7: Findings and Observations
print("\nFindings and Observations:")
print("1. The dataset has 891 entries with columns like PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Embarked.")
print("2. Missing values were present in Age (177), Cabin (687), and Embarked (2). Cabin was dropped due to excessive missing data, Age was filled with the mean, and Embarked with the mode.")
print("3. Survival rate was higher for females (74%) compared to males (19%), indicating gender played a significant role.")
print("4. Passengers in higher classes (1st class: 63% survival) had better survival rates than lower classes (3rd class: 24%).")
print("5. Age distribution shows a peak around 30, with survivors tending to be slightly younger on average.")
print("6. Fare and Age scatter plot suggests higher fares (likely associated with higher classes) correlate with better survival.")
print("7. Overall, factors like gender, class, and possibly fare were key predictors of survival on the Titanic.")
