import numpy as np

def lda_classify(X_train: list, y_train: list, X_test: list) -> list:
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=np.float64)
    classes = np.unique(y_train)
    means = np.asarray([X_train[y_train == label].mean(axis=0) for label in classes])
    priors = np.asarray([np.mean(y_train == label) for label in classes])
    scatter = np.zeros((X_train.shape[1], X_train.shape[1]), dtype=np.float64)
    for label, mean in zip(classes, means):
        centered = X_train[y_train == label] - mean
        scatter += centered.T @ centered
    covariance = scatter / (len(X_train) - len(classes)) + 1e-6 * np.eye(X_train.shape[1])
    solved_means = np.linalg.solve(covariance, means.T).T
    scores = X_test @ solved_means.T - 0.5 * np.sum(means * solved_means, axis=1) + np.log(priors)
    return [int(value) for value in classes[np.argmax(scores, axis=1)]]