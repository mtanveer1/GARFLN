import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import os
import warnings

warnings.filterwarnings("ignore")  # Suppress warnings for cleaner output

class GARFLN:
    def __init__(self, n_intrinsic=100, n_extrinsic=50, alpha=1.0, beta=0.1, sigma=1.0, lambda_reg=1e-3, epsilon=1e-6):

        self.n_intrinsic = n_intrinsic
        self.n_extrinsic = n_extrinsic
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma
        self.lambda_reg = lambda_reg
        self.epsilon = epsilon
        self.W = None  # Output weights
        self.b = None  # Output bias
        self.anchor_points = None
        self.radii = None
        self.intrinsic_weights = None
        self.extrinsic_weights = None
        self.extrinsic_biases = None
        self.reference_point = None
        self.classes_ = None  # Store class labels
        self.metrics_ = {}  

    def geodesic_distance(self, x, y):
        """
        Compute geodesic distance between points x and y on the manifold.
        Placeholder: For Euclidean manifold, use Euclidean distance.
        """
        return np.linalg.norm(x - y, axis=-1)

    def curvature(self, x):
        """
        Estimate sectional curvature at point x.
        Placeholder: Assume zero curvature (Euclidean).
        """
        return 0.0  # Flat manifold for simplicity

    def log_map(self, x, y):

        return y - x

    def exp_map(self, x, v):
 
        return x + v

    def geodesic_kernel(self, d, r):
    
        gaussian_term = np.exp(-d**2 / (2 * r**2))
        cosine_term = np.cos(np.pi * d / (2 * r))
        return gaussian_term * cosine_term

    def intrinsic_features(self, X):
  
        n_samples = X.shape[0]
        features = np.zeros((n_samples, self.n_intrinsic))
        
        for j in range(self.n_intrinsic):
            c_j = self.anchor_points[j]
            r_j = self.radii[j]
            d_j = np.array([self.geodesic_distance(x, c_j) for x in X])
            features[:, j] = self.geodesic_kernel(d_j, r_j)
        
        return features

    def extrinsic_features(self, X):
   
        n_samples = X.shape[0]
        features = np.zeros((n_samples, self.n_extrinsic))
        
        Z = np.array([self.log_map(self.reference_point, x) for x in X])
        
        for k in range(self.n_extrinsic):
            w_k = self.extrinsic_weights[k]
            b_k = self.extrinsic_biases[k]
            features[:, k] = np.maximum(0, np.dot(Z, w_k) + b_k)
        
        return features

    def softmax(self, X):

        exp_X = np.exp(X - np.max(X, axis=1, keepdims=True))  # Numerical stability
        return exp_X / np.sum(exp_X, axis=1, keepdims=True)

    def fit(self, X, y):

        n_samples, n_features = X.shape
        
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        
        y_one_hot = np.zeros((n_samples, n_classes))
        for i, label in enumerate(y):
            y_one_hot[i, np.where(self.classes_ == label)[0]] = 1

        effective_n_intrinsic = min(self.n_intrinsic, n_samples)
        
        indices = np.random.choice(n_samples, effective_n_intrinsic, replace=False)
        self.anchor_points = X[indices]
        
        self.radii = np.array([
            self.alpha / np.sqrt(np.abs(self.curvature(c_j)) + self.epsilon)
            for c_j in self.anchor_points
        ])
        
        self.intrinsic_weights = np.random.normal(0, self.sigma, effective_n_intrinsic)
        
        self.reference_point = X[np.random.randint(n_samples)]

        self.extrinsic_weights = np.random.normal(0, self.sigma, (self.n_extrinsic, n_features))
        self.extrinsic_biases = np.random.normal(0, self.sigma, self.n_extrinsic)

        Phi = self.intrinsic_features(X)
        
        V = np.zeros((n_samples, n_features))
        for i, x in enumerate(X):
            v_i = np.zeros(n_features)
            for j in range(effective_n_intrinsic):
                w_j = self.intrinsic_weights[j]
                phi_j = Phi[i, j]
                log_x_cj = self.log_map(x, self.anchor_points[j])
                v_i += w_j * phi_j * log_x_cj
            V[i] = v_i
        X_tilde = np.array([self.exp_map(x, self.beta * v) for x, v in zip(X, V)])
        
        Phi_tilde = self.intrinsic_features(X_tilde)
        
        Psi = self.extrinsic_features(X)

        F = np.hstack([Phi_tilde, Psi])

        A = np.dot(F.T, F) + self.lambda_reg * np.eye(effective_n_intrinsic + self.n_extrinsic)
        B = np.dot(F.T, y_one_hot)
        self.W = np.linalg.solve(A, B)
        
        self.b = np.mean(y_one_hot - np.dot(F, self.W), axis=0)
        
        self._compute_metrics(X, y, split="train")
        
        return self

    def predict_proba(self, X):
       
        Phi = self.intrinsic_features(X)
        
        V = np.zeros((X.shape[0], X.shape[1]))
        for i, x in enumerate(X):
            v_i = np.zeros(X.shape[1])
            for j in range(len(self.intrinsic_weights)):
                w_j = self.intrinsic_weights[j]
                phi_j = Phi[i, j]
                log_x_cj = self.log_map(x, self.anchor_points[j])
                v_i += w_j * phi_j * log_x_cj
            V[i] = v_i
        X_tilde = np.array([self.exp_map(x, self.beta * v) for x, v in zip(X, V)])
        
        Phi_tilde = self.intrinsic_features(X_tilde)
        Psi = self.extrinsic_features(X)
        F = np.hstack([Phi_tilde, Psi])
        
        logits = np.dot(F, self.W) + self.b
        return self.softmax(logits)

    def predict(self, X):
        
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def _compute_metrics(self, X, y, split="train"):
       
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)
        
        # Compute metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y, y_pred, average='weighted', zero_division=0)
        conf_matrix = confusion_matrix(y, y_pred, labels=self.classes_)
        
        # Store metrics
        self.metrics_[split] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': conf_matrix
        }

    def score(self, X, y):
        
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)

# Example Usage
if __name__ == "__main__":
    directory = '.'
    file_list = os.listdir(directory)

    for file_name in file_list:
        if file_name.endswith(".csv"):
            file_path = os.path.join(directory, file_name)
            print(directory)
            print(file_name)
            file_data = np.loadtxt(file_path, delimiter=',')

            X = file_data[:, :-1]  # Features
            y = file_data[:, -1]

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

            # Scale data
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            train = np.concatenate((X_train, y_train.reshape(-1, 1)), axis=1)
            test = np.concatenate((X_test, y_test.reshape(-1, 1)), axis=1)

            N_int = 10
            N_ext = 50
            alph = 0.1  
            betaa = 0.01
            lambd = 1000
            
            model = GARFLN(
                n_intrinsic=N_int,
                n_extrinsic=N_ext,
                alpha=alph,
                beta=betaa,
                sigma=1.0,
                lambda_reg=lambd,
                epsilon=1e-6
            )
            model.fit(train[:, :-1], train[:, -1])

            # Compute test metrics
            model._compute_metrics(test[:, :-1], test[:, -1], split="test")

            TestAcc = model.metrics_["test"]['accuracy']
            print(f"Test Accuracy: {TestAcc:.4f}")

            