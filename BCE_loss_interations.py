import numpy as np
from sklearn import datasets
from sklearn.preprocessing import PolynomialFeatures
from matplotlib import pyplot as plt


# Generate synthetic data

X, y = datasets.make_classification(n_samples=100, n_features=2, n_classes=2,
                                    n_clusters_per_class=1, n_informative=2, n_redundant=0, n_repeated=0,
                                    random_state=10)

y = y[:, np.newaxis]   #reshape y to make it a column vector

# Function to compute polynomial features
def phi_poly(X, degree=3):
    pf = PolynomialFeatures(degree=degree).fit(X)
    return pf

# Function to transform data using polynomial features
def phi_transform(X, pf):
    return pf.transform(X)

# Sigmoid activation function
def sigmoid(Z):
    return 1. / (1 + np.exp(-Z))

# Binary cross-entropy (BCE) loss function
def BCE_loss(y, y_hat):
    return np.sum(-(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))

# Gradient computation for logistic regression
def gradient(Phi_X, y, y_hat):
    return Phi_X.dot(y_hat - y)


def binary_cross_entropy_loss_iter():
    # Generate polynomial features of degree 2
    pf = phi_poly(X, 2)

    # Transform input data using the polynomial features
    Phi_X = phi_transform(X, pf).T

    # Initialize model parameters
    w = np.random.randn(6, 1)

    # Compute initial predictions and loss
    Z = Phi_X.T.dot(w)
    y_hat = sigmoid(Z)
    losses = []
    losses.append(BCE_loss(y, y_hat))

    # Gradient descent parameters
    alpha = 0.001
    iters = 100


    # Gradient Descent loop
    for i in range(iters):
        # Update model parameters using gradient descent
        w = w - alpha * gradient(Phi_X, y, y_hat)

        # Compute new predictions and loss
        Z = Phi_X.T.dot(w)
        y_hat = sigmoid(Z)
        losses.append(BCE_loss(y, y_hat))

    # Convert losses to a numpy array for plotting
    losses = np.array(losses)

    # Plot the losses over iterations
    step = 5
    sample_idx = np.arange(0, len(losses), step)
    plt.plot(np.arange(len(losses[sample_idx])), losses[sample_idx], '--r')
    plt.scatter(np.arange(len(losses[sample_idx])), losses[sample_idx], c='green', marker='o')

    # Add labels and title to the plot
    plt.xlabel('Iterations')
    plt.ylabel('BCE Loss')
    plt.title('Logistic Regression - Gradient Descent')

    # Add grid to the plot
    plt.grid()
    plt.show()