import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=23)

model = RandomForestClassifier(random_state=23)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt="g", cmap="winter")
plt.ylabel("Predicted", fontsize=13)
plt.xlabel("Actual", fontsize=13)
plt.title("Multi-class Confusion Matrix", fontsize=17)
plt.show()
