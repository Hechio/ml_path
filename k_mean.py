import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import euclidean_distances as dis_score
from sklearn.preprocessing import OrdinalEncoder
import pandas as pd
import numpy as np

def update_clusters(x, y, Cx, Cy):
  # Converting data points and centers into array of arrays for using dis_score
  data_points = [[x[i], y[i]] for i in range(len(x))]
  centers = [[Cx[i], Cy[i]] for i in range(len(Cx))]

  # Computing dissimilarity scores using sklearn
  dissimilarity_scores = dis_score(data_points, centers)

  # Making a list of tuples for index column of DataFrame df
  points_4_index = [(pt[0], pt[1]) for pt in data_points]

  # Creating a DataFrame to represents clusters in tabular form
  df = pd.DataFrame(dissimilarity_scores,
                  index = points_4_index,
                  columns = ['C1(1,1)', 'C2(7,2)', 'C3(5,6.5)'])
  df.index.name = 'Data Points'

  # Assigning clusters to each data point by selecting the centroid that is least distant from it
  df['Clusters'] = df.idxmin(axis=1)

  # Adding an encoded column based on df['Clusters] so that all data points within a clusters
  # get the same color as plt.scatter takes a parameter "c" which is an array-like or list of colors
  encoder = OrdinalEncoder()
  df['Clusters_encoded'] = encoder.fit_transform(df[['Clusters']])
  df = df.astype({'Clusters_encoded':'int'})

  return df


# Updating means for centroids
def update_centroids(df):
    means = np.zeros([len(df['Clusters_encoded'].unique()), 2])
    for cluster_id in df['Clusters_encoded'].unique():
        count = 0
        for pt in df.index.where(df['Clusters_encoded'] == cluster_id):
            if pd.notna(pt):  # Filtering out 'nan'
                means[cluster_id][0] += pt[0]
                means[cluster_id][1] += pt[1]
                count += 1

        if count > 0:
            means[cluster_id][0] /= count
            means[cluster_id][1] /= count

    return means

    # define color matching
def map_colors(val):
    if val == 0:
        return 'red'
    elif val == 1:
        return 'blue'
    elif val == 2:
        return 'green'

def kmeans():
    x = [1, 2, 2, 2.5, 3, 4, 4, 5, 5, 5.5, 6, 6, 6, 6.5, 7]
    y = [2, 1, 1.5, 3.5, 4, 3.5, 7.5, 6, 7, 2, 1.5, 3, 5.5, 5, 2.5]

        #Assigning random positions to centroids
    Cx = [1, 7, 5]; Cy = [1, 2, 6.5];

# Change the no. of iterations to observe the change in clusters
    iterations = 4
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    axs = axs.ravel()
    for i in range(iterations):
        df = update_clusters(x, y, Cx, Cy)
        colors = map(map_colors, df['Clusters_encoded'].values)
        axs[i].scatter(x=x, y=y, c=list(colors), alpha=0.5)
        axs[i].scatter(x=Cx, y=Cy, marker='s', c=['red', 'blue', 'green'], alpha=0.5, s=75)
        axs[i].title.set_text('Iterations ' + str(i+1))
        means = update_centroids(df)
        Cx, Cy = means[:, 0], means[:, 1]

    plt.show()