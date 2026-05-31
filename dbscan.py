from sklearn.metrics.pairwise import euclidean_distances as dis_score
import numpy as np

x = np.array([1, 2, 2, 2.5, 3, 4, 4, 5, 5, 5.5, 6, 6, 6, 6.5, 7, 1])
y = np.array([2, 1, 1.5, 3.5, 4, 3.5, 7.5, 6, 7, 2, 1.5, 3, 5.5, 5, 2.5, 8])

data_points = [[x[i], y[i]] for i in range(len(x))]
Pt = input()
Px, Py = Pt.split(',')
print(f"Dissimilarity scores for point ({Px}, {Py}):\n",dis_score(data_points, [[Px, Py]]))