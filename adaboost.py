from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.ensemble import AdaBoostClassifier


X, y = make_classification(n_samples=1000, n_features=4, n_informative=2, n_redundant=0, random_state=0, shuffle=False)

X_train, X_test, y_train, y_test = train_test_split(X,y, random_state = 42,test_size = 0.2)
print(X_train.shape,X_test.shape,y_train.shape,y_test.shape)

clf_classifier = AdaBoostClassifier()

# Initialize lists to store training and testing accuracies
train_accuracies = []
test_accuracies = []

# Define a range of values for n_estimators (number of trees in the forest)
n_estimators_values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

for n_estimators in n_estimators_values:
    # Fit the classifier to the training data
    clf_classifier.n_estimators = n_estimators
    clf_classifier.fit(X_train, y_train)

    # Calculate training accuracy
    train_pred = clf_classifier.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)
    train_accuracies.append(train_accuracy)

    # Make predictions on the test data
    y_pred = clf_classifier.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    test_accuracies.append(test_accuracy)

accuracy = accuracy_score(y_test,y_pred)
print("Accuracy of AdaBoost using sklearn is: ",accuracy)


# Plot training and testing accuracies as scatter plots
plt.figure(figsize=(10, 6))
plt.scatter(n_estimators_values, train_accuracies, label='Training Accuracy', marker='o')
plt.scatter(n_estimators_values, test_accuracies, label='Testing Accuracy', marker='o')
plt.plot(n_estimators_values, train_accuracies, linestyle='-')
plt.plot(n_estimators_values, test_accuracies, linestyle='-')
plt.xlabel('Number of Estimators (Trees)')
plt.ylabel('Accuracy')
plt.title('AdaBoost Training and Testing Accuracies')
plt.legend()
plt.grid(True)
plt.savefig("AdaBoost", dpi = 300)
plt.show()
