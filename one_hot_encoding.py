import numpy as np
import matplotlib.pyplot as plt

# Creating data set
# A
a = [0, 0, 1, 1, 0, 0,
     0, 1, 0, 0, 1, 0,
     1, 1, 1, 1, 1, 1,
     1, 0, 0, 0, 0, 1,
     1, 0, 0, 0, 0, 1]

# B
b = [0, 1, 1, 1, 1, 0,
     0, 1, 0, 0, 1, 0,
     0, 1, 1, 1, 1, 0,
     0, 1, 0, 0, 1, 0,
     0, 1, 1, 1, 1, 0]
# C
c = [0, 1, 1, 1, 1, 0,
     0, 1, 0, 0, 0, 0,
     0, 1, 0, 0, 0, 0,
     0, 1, 0, 0, 0, 0,
     0, 1, 1, 1, 1, 0]

# Creating labels
y = [[1, 0, 0],
     [0, 1, 0],
     [0, 0, 1]]

# visualizing the data, ploting A.
plt.imshow(np.array(a).reshape(5, 6))
plt.show()


# converting data and labels into numpy array
x = np.array([a, b, c])
# Labels are also converted into NumPy array
y = np.array(y)

np.random.seed(42) # seed function to generate the same random value
n_x = 30
n_h1 = 5
n_h2 = 4
n_y = 3
w1 = np.random.randn(n_x, n_h1)
w2 = np.random.randn(n_h1, n_h2)
w3 = np.random.randn(n_h2, n_y)
b1 = np.zeros((1, n_h1))
b2 = np.zeros((1, n_h2))
b3 = np.zeros((1, n_y))
learning_rate = 0.01
epochs = 10000

print("\nFeatures:\n", x)
print("\nLabels:\n", y)
print("\n Number of nodes in the input layer:", n_x)
print("\n Number of nodes in the first hidden layer:", n_h1)
print("\n Number of nodes in the second hidden layer:", n_h2)
print("\n Shape of weights in the first hidden layer:", w1.shape)
print("\n Shape of weights in the second hidden layer:", w2.shape)
print("\n Shape of bias in the first hidden layer:", b1.shape)
print("\n Shape of bias in the second hidden layer:", b2.shape)
print("\n Learning rate:", learning_rate)
print("\n Epochs:", epochs)