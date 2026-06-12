import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


def true_fun(X):
    return np.cos(1.5 * np.pi * X)


np.random.seed(0)
n_samples = 30
degrees = [1, 4, 15]
X = np.sort(np.random.rand(n_samples))
y = true_fun(X) + np.random.randn(n_samples) * 0.1

plt.figure(figsize=(14, 5))

for index, degree in enumerate(degrees, start=1):
    ax = plt.subplot(1, len(degrees), index)
    plt.setp(ax, xticks=(), yticks=())

    pipeline = Pipeline(
        [
            ("polynomial_features", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear_regression", LinearRegression()),
        ]
    )

    pipeline.fit(X[:, np.newaxis], y)
    scores = cross_val_score(
        pipeline,
        X[:, np.newaxis],
        y,
        scoring="neg_mean_squared_error",
        cv=10,
    )

    X_test = np.linspace(0, 1, 100)
    plt.plot(X_test, pipeline.predict(X_test[:, np.newaxis]), label="Model")
    plt.plot(X_test, true_fun(X_test), label="True Function")
    plt.scatter(X, y, edgecolor="y", s=20, marker="^", label="Samples")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim((0, 1))
    plt.ylim((-2, 2))
    plt.legend(loc="best")
    plt.title(f"Degree {degree}\nMSE = {-scores.mean():.2e}(+/- {scores.std():.2e})")

plt.show()
