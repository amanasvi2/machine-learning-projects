"""
File: semisupervised.py
Project: autograder_test_files
File Created: September 2020
Author: Shalini Chaudhuri (you@you.you)
Updated: September 2022, Arjun Agarwal
"""
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from tqdm import tqdm
SIGMA_CONST = 1e-06
LOG_CONST = 1e-32


def complete_(data):
    """	
	Args:
	    data: N x (D+1) numpy array where the last column is the labels
	Return:
	    labeled_complete: n x (D+1) array (n <= N) where values contain both complete features and labels
	"""
    mask = ~np.isnan(data).any(axis=1)
    return data[mask]


def incomplete_(data):
    """	
	Args:
	    data: N x (D+1) numpy array where the last column is the labels
	Return:
	    labeled_incomplete: n x (D+1) array (n <= N) where values contain incomplete features but complete labels
	"""
    mask = ~np.isnan(data[:, -1]) & np.isnan(data[:, :-1]).any(axis=1)
    return data[mask]


def unlabeled_(data):
    """	
	Args:
	    data: N x (D+1) numpy array where the last column is the labels
	Return:
	    unlabeled_complete: n x (D+1) array (n <= N) where values contain complete features but incomplete labels
	"""
    mask = np.isnan(data[:, -1]) & ~np.isnan(data[:, :-1]).any(axis=1)
    return data[mask]


class CleanData(object):

    def __init__(self):
        pass

    def pairwise_dist(self, x, y):
        """		
		Args:
		    x: N x D numpy array
		    y: M x D numpy array
		Return:
		    dist: N x M array, where dist[i, j] is the euclidean distance between
		    x[i, :] and y[j, :]
		"""
        dist = np.sqrt(np.sum((x[:, np.newaxis, :] - y[np.newaxis, :, :]) ** 2, axis=2))
        return dist

    def __call__(self, incomplete_points, complete_points, K, **kwargs):
        """		
		Function to clean or "fill in" NaN values in incomplete data points based on
		the average value for that feature for the K-nearest neighbors in the complete data points.
		
		Args:
		    incomplete_points: N_incomplete x (D+1) numpy array, the incomplete labeled observations
		    complete_points:   N_complete   x (D+1) numpy array, the complete labeled observations
		    K: integer, corresponding to the number of nearest neighbors you want to base your calculation on
		    kwargs: any other args you want
		Return:
		    clean_points: (N_complete + N_incomplete) x (D+1) numpy array, containing both the complete points and recently filled points
		
		Notes:
		    (1) The first D columns are features, and the last column is the class label
		    (2) There may be more than just 2 class labels in the data (e.g. labels could be 0,1,2 or 0,1,2,...,M)
		    (3) There will be at most 1 missing feature value in each incomplete data point (e.g. no points will have more than one NaN value)
		    (4) You want to find the k-nearest neighbors, from the complete dataset, with the same class labels;
		    (5) There may be missing values in any of the features. It might be more convenient to address each feature at a time.
		    (6) Do NOT use a for-loop over N_incomplete; you MAY use a for-loop over the M labels and the D features (e.g. omit one feature at a time)
		    (7) You do not need to order the rows of the return array clean_points in any specific manner
		"""
        clean_points = np.copy(incomplete_points)
        for i in range(incomplete_points.shape[0]):
            point = incomplete_points[i, :-1]
            label = incomplete_points[i, -1]            
            same_label_mask = complete_points[:, -1] == label
            same_label_points = complete_points[same_label_mask, :-1]            
            distances = self.pairwise_dist(point[np.newaxis, :], same_label_points)
            nearest_indices = np.argsort(distances)[:K]            
            for j in range(point.shape[0]):
                if np.isnan(point[j]):
                    clean_points[i, j] = np.mean(same_label_points[nearest_indices, j])        
        clean_points = np.vstack((complete_points, clean_points))
        return clean_points


def median_clean_data(data):
    """	
	Args:
	    data: N x (D+1) numpy array where only last column is guaranteed non-NaN values and is the labels
	Return:
	    median_clean: N x (D+1) numpy array where each NaN value in data has been replaced by the median feature value
	Notes:
	    (1) When taking the median of any feature, do not count the NaN value
	    (2) Return all values to max one decimal point
	    (3) The labels column will never have NaN values
	"""
    median_clean = np.copy(data)
    for feature_idx in range(data.shape[1] - 1):
        feature_median = np.nanmedian(data[:, feature_idx])
        nan_mask = np.isnan(data[:, feature_idx])
        median_clean[nan_mask, feature_idx] = feature_median
    return np.round(median_clean, 1)


class SemiSupervised(object):

    def __init__(self):
        pass

    def softmax(self, logit):
        """		
		Args:
		    logit: N x D numpy array
		Return:
		    prob: N x D numpy array where softmax has been applied row-wise to input logit
		"""
        logit -= np.max(logit, axis=1, keepdims=True)
        exp_logit = np.exp(logit)
        prob = exp_logit / np.sum(exp_logit, axis=1, keepdims=True)
        return prob

    def logsumexp(self, logit):
        """		
		Args:
		    logit: N x D numpy array
		Return:
		    s: N x 1 array where s[i,0] = logsumexp(logit[i,:])
		"""
        max_logit = np.max(logit, axis=1, keepdims=True)
        exp_logit = np.exp(logit - max_logit)
        s = np.log(np.sum(exp_logit, axis=1, keepdims=True)) + max_logit
        return s

    def normalPDF(self, logit, mu_i, sigma_i):
        """		
		Args:
		    logit: N x D numpy array
		    mu_i: 1xD numpy array, the center for the ith gaussian.
		    sigma_i: 1xDxD numpy array, the covariance matrix of the ith gaussian.
		Return:
		    pdf: 1xN numpy array, the probability distribution of N data for the ith gaussian
		
		Hint:
		    np.diagonal() should be handy.
		"""
        diff = logit - mu_i
        inv_sigma = np.linalg.inv(sigma_i + SIGMA_CONST * np.eye(sigma_i.shape[0]))
        det_sigma = np.linalg.det(sigma_i + SIGMA_CONST * np.eye(sigma_i.shape[0]))
        exponent = -0.5 * np.sum(diff @ inv_sigma * diff, axis=1)
        normalization = 1.0 / np.sqrt((2 * np.pi) ** logit.shape[1] * det_sigma)
        pdf = normalization * np.exp(exponent)
        return pdf

    def _init_components(self, points, K, **kwargs):
        """		
		Args:
		    points: Nx(D+1) numpy array, the observations
		    K: number of components
		    kwargs: any other args you want
		Return:
		    pi: numpy array of length K; contains the prior probabilities of each class k
		    mu: KxD numpy array, the center for each gaussian.
		    sigma: KxDxD numpy array, the diagonal standard deviation of each gaussian.
		
		Hint:
		    1. Given that the data is labeled, what's the best estimate for pi?
		    2. Using the labels, you can look at individual clusters and estimate the best value for mu, sigma
		"""
        labeled_points = points[~np.isnan(points[:, -1])]
        unique_labels = np.unique(labeled_points[:, -1])
        pi = np.zeros(K)
        mu = np.zeros((K, points.shape[1] - 1))
        sigma = np.zeros((K, points.shape[1] - 1, points.shape[1] - 1))
        
        for i, label in enumerate(unique_labels):
            cluster_points = labeled_points[labeled_points[:, -1] == label][:, :-1]
            pi[i] = cluster_points.shape[0] / labeled_points.shape[0]
            mu[i] = np.mean(cluster_points, axis=0)
            sigma[i] = np.cov(cluster_points, rowvar=False)
        
        return pi, mu, sigma

    def _ll_joint(self, points, pi, mu, sigma, **kwargs):
        """		
		Args:
		    points: NxD numpy array, the observations
		    pi: np array of length K, the prior of each component
		    mu: KxD numpy array, the center for each gaussian.
		    sigma: KxDxD numpy array, the diagonal standard deviation of each gaussian.
		Return:
		    ll(log-likelihood): NxK array, where ll(i, j) = log pi(j) + log NormalPDF(points_i | mu[j], sigma[j])
		"""
        N, D = points.shape
        K = pi.shape[0]
        ll = np.zeros((N, K))
        for k in range(K):
            ll[:, k] = np.log(pi[k] + LOG_CONST) + np.log(self.normalPDF(points, mu[k], sigma[k]) + LOG_CONST)
        return ll

    def _E_step(self, points, pi, mu, sigma, **kwargs):
        """		
		Args:
		    points: NxD numpy array, the observations
		    pi: np array of length K, the prior of each component
		    mu: KxD numpy array, the center for each gaussian.
		    sigma: KxDxD numpy array, the diagonal standard deviation of each gaussian.
		Return:
		    gamma: NxK array, the posterior distribution (a.k.a, the soft cluster assignment) for each observation.
		
		Hint: You should be able to do this with just a few lines of code by using _ll_joint() and softmax() defined above.
		"""
        ll_joint = self._ll_joint(points, pi, mu, sigma)
        gamma = self.softmax(ll_joint)
        return gamma

    def _M_step(self, points, gamma, **kwargs):
        """		
		Args:
		    points: NxD numpy array, the observations
		    gamma: NxK array, the posterior distribution (a.k.a, the soft cluster assignment) for each observation.
		Return:
		    pi: np array of length K, the prior of each component
		    mu: KxD numpy array, the center for each gaussian.
		    sigma: KxDxD numpy array, the diagonal standard deviation of each gaussian.
		
		Hint:  There are formulas in the slide.
		"""
        raise NotImplementedError

    def __call__(self, points, K, max_iters=100, abs_tol=1e-16, rel_tol=
        1e-16, **kwargs):
        """		
		Args:
		    points: N x (D+1) numpy array, where
		        - N is # points,
		        - D is the number of features,
		        - the last column is the point labels (when available) or NaN for unlabeled points
		    K: integer, number of clusters
		    max_iters: maximum number of iterations
		    abs_tol: convergence criteria w.r.t absolute change of loss
		    rel_tol: convergence criteria w.r.t relative change of loss
		    kwargs: any additional arguments you want
		Return:
		    pi, mu, sigma: (1xK np array, KxD numpy array, KxDxD numpy array)
		
		Hint: Look at Table 1 in the paper
		"""
        labeled_points = points[~np.isnan(points[:, -1])]
        unlabeled_points = points[np.isnan(points[:, -1])][:, :-1]
        all_points = np.vstack((labeled_points[:, :-1], unlabeled_points))
        pi, mu, sigma = self._init_components(labeled_points, K)
        prev_loss = np.inf
        
        for it in range(max_iters):
            gamma = self._E_step(all_points, pi, mu, sigma)
            pi, mu, sigma = self._M_step(all_points, gamma)
            ll_joint = self._ll_joint(all_points, pi, mu, sigma)
            loss = -np.sum(self.logsumexp(ll_joint))            
            if np.abs(loss - prev_loss) < abs_tol or np.abs((loss - prev_loss) / prev_loss) < rel_tol:
                break
            prev_loss = loss
        return pi, mu, sigma


class ComparePerformance(object):

    def __init__(self):
        pass

    @staticmethod
    def accuracy_semi_supervised(training_data, validation_data, K: int
        ) ->float:
        """
        Train a classification model using your SemiSupervised object on the training_data.
        Classify the validation_data using the trained model
        Return the accuracy score of the model's predicted classification of the validation_data

        Args:
            training_data: N_t x (D+1) numpy array, where
                - N_t is the number of data points in the training set,
                - D is the number of features, and
                - the last column represents the labels (when available) or a flag that allows you to separate the unlabeled data.
            validation_data: N_v x(D+1) numpy array, where
                - N_v is the number of data points in the validation set,
                - D is the number of features, and
                - the last column are the labels
            K: integer, number of clusters for SemiSupervised object
        Return:
            accuracy: floating number

        Note: validation_data will NOT include any unlabeled points
        """
        pi, mu, sigma = SemiSupervised()(training_data, K)
        classification_probs = SemiSupervised()._E_step(validation_data[:,
            :-1], pi, mu, sigma)
        classification = np.argmax(classification_probs, axis=1)
        semi_supervised_score = accuracy_score(validation_data[:, -1],
            classification)
        return semi_supervised_score

    @staticmethod
    def accuracy_GNB(training_data, validation_data) ->float:
        """
        Train a Gaussion Naive Bayes classification model (sklearn implementation) on the training_data.
        Classify the validation_data using the trained model
        Return the accuracy score of the model's predicted classification of the validation_data

        Args:
            training_data: N_t x (D+1) numpy array, where
                - N is the number of data points in the training set,
                - D is the number of features, and
                - the last column represents the labels
            validation_data: N_v x (D+1) numpy array, where
                - N_v is the number of data points in the validation set,
                - D is the number of features, and
                - the last column are the labels
        Return:
            accuracy: floating number

        Note: both training_data and validation_data will NOT include any unlabeled points
        """
        gnb_model = GaussianNB()
        gnb_model.fit(training_data[:, :-1], training_data[:, -1])
        gnb_score = gnb_model.score(validation_data[:, :-1],
            validation_data[:, -1])
        return gnb_score

    @staticmethod
    def accuracy_comparison():
        all_data = np.loadtxt('data/data.csv', delimiter=',')
        labeled_complete = complete_(all_data)
        labeled_incomplete = incomplete_(all_data)
        unlabeled = unlabeled_(all_data)
        cleaned_data = CleanData()(labeled_incomplete, labeled_complete, 10)
        cleaned_and_unlabeled = np.concatenate((cleaned_data, unlabeled), 0)
        labeled_data = np.concatenate((labeled_complete, labeled_incomplete), 0
            )
        median_cleaned_data = median_clean_data(labeled_data)
        print(f'All Data shape:                 {all_data.shape}')
        print(f'Labeled Complete shape:         {labeled_complete.shape}')
        print(f'Labeled Incomplete shape:       {labeled_incomplete.shape}')
        print(f'Labeled shape:                  {labeled_data.shape}')
        print(f'Unlabeled shape:                {unlabeled.shape}')
        print(f'Cleaned data shape:             {cleaned_data.shape}')
        print(f'Cleaned + Unlabeled data shape: {cleaned_and_unlabeled.shape}')
        validation = np.loadtxt('data/validation.csv', delimiter=',')
        accuracy_complete_data_only = ComparePerformance.accuracy_GNB(
            labeled_complete, validation)
        accuracy_cleaned_data = ComparePerformance.accuracy_GNB(cleaned_data,
            validation)
        accuracy_median_cleaned_data = ComparePerformance.accuracy_GNB(
            median_cleaned_data, validation)
        accuracy_semi_supervised = ComparePerformance.accuracy_semi_supervised(
            cleaned_and_unlabeled, validation, 2)
        print('===COMPARISON===')
        print(
            f'Supervised with only complete data, GNB Accuracy: {np.round(100.0 * accuracy_complete_data_only, 3)}%'
            )
        print(
            f'Supervised with KNN clean data, GNB Accuracy:     {np.round(100.0 * accuracy_cleaned_data, 3)}%'
            )
        print(
            f'Supervised with Median clean data, GNB Accuracy:    {np.round(100.0 * accuracy_median_cleaned_data, 3)}%'
            )
        print(
            f'SemiSupervised Accuracy:                          {np.round(100.0 * accuracy_semi_supervised, 3)}%'
            )
