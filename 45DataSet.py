import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('online_vs_offline_learning_dataset.csv')

df.head()


sns.boxplot(x='Learning_Mode', y='Exam_Score', data=df)
plt.title('Exam Score in relation to Learning Mode')
plt.show()


sns.boxplot(x='Subject', y='Exam_Score', data=df)
plt.title('Subject in relation to Learning Mode')
plt.show()
sns.regplot(x='Study_Hours', y='Exam_Score', data=df)
plt.title('Study Hours in relation to Exam Score')
plt.show()

sns.lmplot(
    data=df,
    x="Retention_Score",
    y="Exam_Score",
    col="Learning_Mode",
)

plt.show()
sns.regplot(x='Focus_Level', y='Exam_Score', data=df)
plt.title('Focus Level to Exam Score')
plt.show()

sns.lmplot(
    data=df,
    x="Focus_Level",
    y="Exam_Score",
    col="Learning_Mode",
)
plt.show()
print("LEARNING MODE")
df['Learning_Mode'] = df['Learning_Mode'].map({'Online': 1, 'Offline': 0})

X = sm.add_constant(df['Learning_Mode'])
y = df['Exam_Score']

model = sm.OLS(y, X).fit()

model.summary()

print(model.summary())
print("SUBJECT")
X = pd.get_dummies(df['Subject'], drop_first=True)
X = sm.add_constant(X)
X = X.astype(int)

y = df['Exam_Score']

model = sm.OLS(y, X).fit()
print(model.summary())
print("STUDY HOURS")
X = sm.add_constant(df['Study_Hours'])
y = df['Exam_Score']

model = sm.OLS(y, X).fit()

model.summary()
print(model.summary())
print("RETENTION LEVEL")
X = sm.add_constant(df['Retention_Score'])
y = df['Exam_Score']

model = sm.OLS(y, X).fit()

model.summary()
print(model.summary())
print("FOCUS LEVEL")
X = sm.add_constant(df['Focus_Level'])
y = df['Exam_Score']

model = sm.OLS(y, X).fit()

model.summary()
print(model.summary())


