import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


actual = np.array(
    ["Dog", "Dog", "Dog", "Not Dog", "Dog", "Not Dog", "Dog", "Dog", "Not Dog", "Not Dog"]
)
predicted = np.array(
    ["Dog", "Not Dog", "Dog", "Not Dog", "Dog", "Dog", "Dog", "Dog", "Not Dog", "Not Dog"]
)

conf_matrix = confusion_matrix(actual, predicted)

sns.heatmap(
    conf_matrix,
    annot=True,
    fmt="g",
    xticklabels=["Dog", "Not Dog"],
    yticklabels=["Dog", "Not Dog"],
    cmap="RdPu",
)
plt.ylabel("Predicted", fontsize=16)
plt.xlabel("Actual", fontsize=16)
plt.title("Confusion Matrix", fontsize=20)
plt.show()
