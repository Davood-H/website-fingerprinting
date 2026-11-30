import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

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

tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

tree.fit(X_train, y_train)
print("Tree Predictions:", tree.predict(X_test))
print(y_test)
train_acc_tree = tree.score(X_train, y_train)
test_acc_tree = tree.score(X_test, y_test)
print(f"Tree (Unscaled) -> Train Acc: {train_acc_tree:.2%}, Test Acc: {test_acc_tree:.2%}\n")
plot_tree(tree,feature_names=['packets', 'bytes', 'duration'],class_names=tree.classes_,filled=True)
plt.show()


forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42
)
forest.fit(X_train, y_train)
print("Forest Predictions:", forest.predict(X_test))
print(y_test)
train_acc_forest = forest.score(X_train, y_train)
test_acc_forest = forest.score(X_test, y_test)
print(f"Forest (Unscaled) -> Train Acc: {train_acc_forest:.2%}, Test Acc: {test_acc_forest:.2%}\n")
feature_importance = forest.feature_importances_
features = X.columns
for (feature, importance) in zip(features, feature_importance):
    print(feature, importance)
