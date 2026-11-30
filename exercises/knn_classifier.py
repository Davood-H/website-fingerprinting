import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

model1 = KNeighborsClassifier(
    n_neighbors=1,
    weights="uniform",
    metric="euclidean"
)

df = pd.read_csv('exercises/visits.csv')
X = df[['packets', 'bytes', 'duration']]
y = df['website']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    shuffle=True,
    stratify=y
)

model1.fit(X_train, y_train)
print("Model 1 Predictions:", model1.predict(X_test))
print(y_test)
train_acc1 = model1.score(X_train, y_train)
test_acc1 = model1.score(X_test, y_test)
print(f"Model 1 (Unscaled) -> Train Acc: {train_acc1:.2%}, Test Acc: {test_acc1:.2%}\n")


model2 = KNeighborsClassifier(
    n_neighbors=1,
    weights="uniform",
    metric="euclidean"
)

scaler = StandardScaler()
X_trainS = scaler.fit_transform(X_train)
X_testS = scaler.transform(X_test)
model2.fit(X_trainS, y_train)
print("Model 2 Predictions:", model2.predict(X_testS))
print(y_test)
train_acc2 = model2.score(X_trainS, y_train)
test_acc2 = model2.score(X_testS, y_test)
print(f"Model 2 (Scaled)   -> Train Acc: {train_acc2:.2%}, Test Acc: {test_acc2:.2%}\n")

print("Scaler means:", scaler.mean_)
print("Scaler scales:", scaler.scale_)

