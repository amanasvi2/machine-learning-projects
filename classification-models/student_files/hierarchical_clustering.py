import numpy as np

class HierarchicalClustering(object):

    def __init__(self, points: np.ndarray):
        self.N, self.D = points.shape
        self.points = points
        self.current_iteration = 0
        self.distances, self.cluster_ids = self.create_distances(points)
        self.clustering = np.zeros((self.N - 1, 4))
        self.cluster_sizes = np.zeros(self.N * 2 - 1)
        self.cluster_sizes[:self.N] = 1

    def create_distances(self, points: np.ndarray) ->np.ndarray:
        """		
		Create the pairwise distance matrix and index map, given points.
		    The distance between a cluster and itself should be np.inf
		Args:
		    points: N x D numpy array where N is the number of points
		Return:
		    distances: N x N numpy array where distances[i][j] is the euclidean distance between points[i, :] and points[j, :].
		               distances[i, i] should always be np.inf in order to calculate the closest clusters more easily
		    cluster_ids: (N,) numpy array where index_array[i] gives the cluster id of the i-th column
		                 and i-th row of distances. Initially, each point i is assigned cluster id i
		"""
        N = points.shape[0]
        distances = np.full((N, N), np.inf)
        for i in range(N):
            for j in range(i + 1, N):
                distances[i, j] = distances[j, i] = np.linalg.norm(points[i] - points[j])
        cluster_ids = np.arange(N)
        return distances, cluster_ids

    def iterate(self):
        """		
		Performs one iteration of the algorithm
		    1. Find the two closest clusters using self.distances (if there are multiple minimums, use the first occurence in flattened array)
		    2. Replace first cluster's row and col with the newly combined cluster distances in self.distances,
		       ensuring distances[i, i] is still np.inf
		    3. Delete second cluster's row and col in self.distances
		    4. Update self.cluster_ids where new cluster's id should be self.N + self.current_iteration,
		       see definition in `create_distances` for more details
		    5. Update self.cluster_sizes, where self.cluster_sizes[i] contains the number of points with cluster id i
		    6. Update self.clustering, where
		       self.clustering[self.current_iteration] = [first cluster id, second cluster id, distance between first and second clusters, size of new cluster]
		    7. Update current_iteration
		Hint:
		You'll need to update self.distances, self.cluster_ids, self.cluster_sizes, self.clustering, and self.current_iteration
		
		While self.distances and self.cluster_ids only keeps information about the current clusters,
		    self.cluster_sizes keep track of sizes for all clusters
		"""
        i, j = np.unravel_index(np.argmin(self.distances), self.distances.shape)
        min_dist = self.distances[i, j]
        new_cluster_id = self.N + self.current_iteration
        new_cluster_size = self.cluster_sizes[i] + self.cluster_sizes[j]
        self.cluster_sizes[new_cluster_id] = new_cluster_size
        self.clustering[self.current_iteration] = [self.cluster_ids[i], self.cluster_ids[j], min_dist, new_cluster_size]
        for k in range(len(self.distances)):
            if k != i and k != j:
                self.distances[i, k] = self.distances[k, i] = min(self.distances[i, k], self.distances[j, k])
        self.distances = np.delete(self.distances, j, axis=0)
        self.distances = np.delete(self.distances, j, axis=1)
        self.cluster_ids[i] = new_cluster_id
        self.cluster_ids = np.delete(self.cluster_ids, j)
        np.fill_diagonal(self.distances, np.inf)
        self.current_iteration += 1

    def fit(self):
        """		
		Fits the model on the dataset by calling `iterate`.
		Each call of `iterate` should combine two clusters, logging what was combined in self.clustering
		
		Return:
		    self.clustering, where self.clustering[iteration_index] = [i, j, distance between i and j, size of new cluster]
		"""
        while self.current_iteration < self.N - 1:
            self.iterate()
        return self.clustering

