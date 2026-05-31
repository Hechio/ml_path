from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd

# https://archive.ics.uci.edu/ml/datasets/Wholesale+customers

# No feature transformation
def phi(x):
    return x


def logistic_regression():
# Load data
    df = pd.read_csv('Wholesalecustomersdata.csv')

    # Select the input features and target labels
    X = df[['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']]
    y = df['Channel']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create the model
    model = LogisticRegression()

    # Fit the model to the training data
    model.fit(phi(X_train), y_train)

    # Calculate the accuracy on the test data
    accuracy = model.score(phi(X_test), y_test)

    # Print the accuracy
    print(f'Test accuracy: {accuracy:.2f}')