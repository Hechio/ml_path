import numpy as np
import matplotlib.pyplot as plt

class Node:
    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, label=None):
        self.feature_idx = feature_idx  # Index of the feature to split on
        self.threshold = threshold      # Threshold value for the split
        self.left = left                # Left child node
        self.right = right              # Right child node
        self.label = label              # Class label (for leaf nodes)

def gini_impurity(y):
    classes, counts = np.unique(y, return_counts=True)
    prob = counts / len(y)
    impurity = 1 - np.sum(prob**2)
    return impurity

def find_best_split(X, y):
    best_gini = float('inf')
    best_feature_idx = None
    best_threshold = None

    for feature_idx in range(X.shape[1]):
        thresholds = np.unique(X[:, feature_idx])
        for threshold in thresholds:
            left_indices = X[:, feature_idx] < threshold
            right_indices = ~left_indices

            left_gini = gini_impurity(y[left_indices])
            right_gini = gini_impurity(y[right_indices])

            weighted_gini = (len(y[left_indices]) * left_gini + len(y[right_indices]) * right_gini) / len(y)

            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feature_idx = feature_idx
                best_threshold = threshold

    return best_feature_idx, best_threshold

def build_tree(X, y, depth=0, max_depth=None):
    if depth == max_depth or len(np.unique(y)) == 1:
        label = np.bincount(y).argmax()
        return Node(label=label)

    feature_idx, threshold = find_best_split(X, y)

    left_indices = X[:, feature_idx] < threshold
    right_indices = ~left_indices

    left_subtree = build_tree(X[left_indices], y[left_indices], depth + 1, max_depth)
    right_subtree = build_tree(X[right_indices], y[right_indices], depth + 1, max_depth)

    return Node(feature_idx=feature_idx, threshold=threshold, left=left_subtree, right=right_subtree)

def predict_single(root, sample):
    if root.label is not None:
        return root.label
    if sample[root.feature_idx] < root.threshold:
        return predict_single(root.left, sample)
    else:
        return predict_single(root.right, sample)

def predict(root, X):
    return np.array([predict_single(root, sample) for sample in X])

# Example usage:
X = np.array([[2.5, 6.7], [3.5, 7.4], [4.5, 1.5], [5.5, 2.1], [6.5, 0.4]])
y = np.array([0, 0, 1, 1, 1])

tree = build_tree(X, y, max_depth=2)

# Test predictions
X_test = np.array([[3.0, 6.8], [6.0, 0.9]])
print("Test data points: ", X_test)
predictions = predict(tree, X_test)
print("Predictions on the test data points: ", predictions)  # Output: [0 1]