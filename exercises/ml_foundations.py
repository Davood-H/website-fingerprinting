import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('exercises/visits.csv')
X = df[['packets', 'bytes', 'duration']]
y = df['website']
print(X)
print(X.shape)
print(y)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    shuffle=True,
    stratify=y
)
print(X_train)
print(X_train.shape)
print(X_test)
print(X_test.shape)

print(y_train)
print(y_train.shape)
print(y_test)
print(y_test.shape)

print(y_train.value_counts())
print(y_test.value_counts())

print("Train features match train labels:", X_train.index.equals(y_train.index))
print("Test features match test labels:", X_test.index.equals(y_test.index))


