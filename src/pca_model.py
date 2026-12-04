from sklearn.decomposition import PCA

def create_pca(variance_to_keep: float):
    if not 0.0 < variance_to_keep < 1.0:
        raise ValueError("PCA variance must be between 0 and 1.")
    return PCA(n_components=variance_to_keep, svd_solver="full", random_state=42)
