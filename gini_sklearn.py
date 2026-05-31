import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score


# Generate a synthetic dataset for classification

n_features = 2

X, y = make_classification(n_samples=100, n_features=n_features,
                                    n_classes=2, n_clusters_per_class=2,
                                    n_informative=n_features, n_redundant=0,n_repeated=0,random_state=100)

feature_names = [f'$x_{str(i+1)}$' for i in range(n_features)]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a decision tree classifier
clf = DecisionTreeClassifier()


# Train the classifier on the training data
clf.fit(X_train, y_train)

# Make predictions on the test data
y_pred = clf.predict(X_test)

# Calculate accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# Plot the decision tree
plt.figure(figsize=(20, 10))
plot_tree(clf, filled=True, rounded=True, feature_names=feature_names, class_names=['Class 0', 'Class 1'])

plt.show()