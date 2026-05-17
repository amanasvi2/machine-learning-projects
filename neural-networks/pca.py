import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class PCA(object):

    def __init__(self):
        self.U = None
        self.S = None
        self.V = None

    def fit(self, X: np.ndarray) ->None:
        """		
		Decompose dataset into principal components by finding the singular value decomposition of the centered dataset X
		You may use the numpy.linalg.svd function
		Don't return anything. You can directly set self.U, self.S and self.V declared in __init__ with
		corresponding values from PCA. See the docstrings below for the expected shapes of U, S, and V transpose
		
		Hint: np.linalg.svd by default returns the transpose of V
		      Make sure you remember to first center your data by subtracting the mean of each feature.
		
		Args:
		    X: (N,D) numpy array corresponding to a dataset
		
		Return:
		    None
		
		Set:
		    self.U: (N, min(N,D)) numpy array
		    self.S: (min(N,D), ) numpy array
		    self.V: (min(N,D), D) numpy array
		"""
        X_centered = X - np.mean(X, axis=0)
        U, S, V = np.linalg.svd(X_centered, full_matrices=False)
        self.U, self.S, self.V = U, S, V

    def transform(self, data: np.ndarray, K: int=2) ->np.ndarray:
        """		
		Transform data to reduce the number of features such that final data (X_new) has K features (columns)
		by projecting onto the principal components.
		Utilize class members that were previously set in fit() method.
		
		Args:
		    data: (N,D) numpy array corresponding to a dataset
		    K: int value for number of columns to be kept
		
		Return:
		    X_new: (N,K) numpy array corresponding to data obtained by applying PCA on data
		
		Hint: Make sure you remember to first center your data by subtracting the mean of each feature.
		"""
        data_center = data - np.mean(data, axis = 0)
        return np.dot(data_center, self.V[:K].T)

    def transform_rv(self, data: np.ndarray, retained_variance: float=0.99
        ) ->np.ndarray:
        """		
		Transform data to reduce the number of features such that the retained variance given by retained_variance is kept
		in X_new with K features
		Utilize self.U, self.S and self.V that were set in fit() method.
		
		Args:
		    data: (N,D) numpy array corresponding to a dataset
		    retained_variance: float value for amount of variance to be retained
		
		Return:
		    X_new: (N,K) numpy array corresponding to data obtained by applying PCA on data, where K is the number of columns
		           to be kept to ensure retained variance value is retained_variance
		
		Hint: Make sure you remember to first center your data by subtracting the mean of each feature.
		"""
        variance = np.cumsum(self.S ** 2) / np.sum(self.S ** 2)
        K = np.searchsorted(variance, retained_variance) + 1
        return self.transform(data, K)

    def get_V(self) ->np.ndarray:
        """		
		Getter function for value of V
		"""
        return self.V

    def visualize(self, X: np.ndarray, y: np.ndarray, fig_title) ->None:
        """		
		You have to plot three different scatterplots (2D and 3D for strongest two features and 2D for two random features) for this function.
		For plotting the 2D scatterplots, use your PCA implementation to reduce the dataset to only 2 (strongest and later random) features.
		You'll need to run PCA on the dataset and then transform it so that the new dataset only has 2 features.
		Create a scatter plot of the reduced data set and differentiate points that have different true labels using color using matplotlib.
		
		Args:
		    xtrain: (N,D) numpy array, where N is number of instances and D is the dimensionality of each instance
		    ytrain: (N,) numpy array, the true labels
		
		Return: None
		"""
        x_pca_2d = self.transform(X, 2)
        x_pca_3d = self.transform(X, 3)
        fig = plt.figure(figsize=(18,5))
        
        # 2d version
        ax1 = fig.add_subplot(1,3,1)
        ax1.scatter(x_pca_2d[:, 0], x_pca_2d[:, 1], c=y, cmap='viridis', edgecolor = 'k')
        ax1.set_xlabel('Principal Component 1')
        ax1.set_ylabel('Principal Component 2')
        ax1.set_title(f'{fig_title}: PCA - Strongest 2 Features')
        
		# 3d version
        ax2 = fig.add_subplot(1,3,2)
        ax2.scatter(x_pca_3d[:, 0], x_pca_3d[:, 1], c=y, cmap='viridis', edgecolor = 'k')
        ax2.set_xlabel('Principal Component 1')
        ax2.set_ylabel('Principal Component 2')
        ax2.set_zlabel('Principal Component 3')
        ax2.set_title(f'{fig_title}: PCA - Strongest 3 Features')
        random_indices = np.random.choice(X.shape[1], 2, replace=False)
        ax3 = fig.add_subplot(1, 3, 3)
        ax3.scatter(X[:, random_indices[0]], X[:, random_indices[1]], c=y, cmap='viridis', edgecolor = 'k')
        ax3.set_xlabel(f'Feature {random_indices[0] + 1}')
        ax3.set_ylabel(f'Feature {random_indices[1] + 1}')
        ax3.set_title(f'{fig_title}: Random 2 Features')
        
        plt.show()
