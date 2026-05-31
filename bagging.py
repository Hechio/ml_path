from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt



# Generate synthetic data for classification
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Create a Bagging classifier with Decision Tree as the base estimator
base_classifier = DecisionTreeClassifier(random_state=42)
bagging_classifier = BaggingClassifier(base_classifier, n_estimators=10, random_state=42)

# Train the Bagging classifier
bagging_classifier.fit(X_train, y_train)


# Initialize lists to store training and testing accuracies
train_accuracies = []
test_accuracies = []

# Define a range of values for n_estimators (number of trees in the forest)
n_estimators_values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

for n_estimators in n_estimators_values:
    # Fit the classifier to the training data
    bagging_classifier.n_estimators = n_estimators
    bagging_classifier.fit(X_train, y_train)

    # Calculate training accuracy
    train_pred = bagging_classifier.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)
    train_accuracies.append(train_accuracy)

    # Make predictions on the test data
    y_pred = bagging_classifier.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    test_accuracies.append(test_accuracy)

print("The accuracy of model on test data is : ", test_accuracy)


# Plot training and testing accuracies as scatter plots
plt.figure(figsize=(10, 6))
plt.scatter(n_estimators_values, train_accuracies, label='Training Accuracy', marker='o')
plt.scatter(n_estimators_values, test_accuracies, label='Testing Accuracy', marker='o')
plt.plot(n_estimators_values, train_accuracies, linestyle='-')
plt.plot(n_estimators_values, test_accuracies, linestyle='-')
plt.xlabel('Number of Estimators (Trees)')
plt.ylabel('Accuracy')
plt.title('Training and Testing Accuracies of Bagging Model')
plt.legend()
plt.grid(True)
plt.show()