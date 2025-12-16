import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import eigs
import warnings

class EncodeResult:
    """Class to hold the result of the encode function (similar to the R list)."""
    def __init__(self, Z, A, V, lam, stepsize, leafIDs, sizes, meta):
        self.Z = Z
        self.A = A
        self.V = V
        self.lambda_ = lam
        self.stepsize = stepsize
        self.leafIDs = leafIDs
        self.sizes = sizes
        self.meta = meta

def encode(rf, x, k=5, stepsize=1):
    """
    Computes the diffusion map of a random forest kernel.
    
    Parameters:
    -----------
    rf : sklearn.ensemble.RandomForest*
        Pre-trained scikit-learn random forest model.
    x : pd.DataFrame or np.ndarray
        Training data for estimating embedding weights.
    k : int
        Dimensionality of the spectral embedding.
    stepsize : int
        Number of steps of a random walk for the diffusion process.
        
    Returns:
    --------
    EncodeResult object
    """
    # Ensure x is a dataframe for metadata processing
    if not isinstance(x, pd.DataFrame):
        x = pd.DataFrame(x)
        
    # Preliminaries
    n_trees = len(rf.estimators_)
    n_samples = x.shape[0]
    
    if k >= n_samples:
        warnings.warn(f'The dimensionality of the embedding space cannot exceed '
                      f'nrow(x) - 1. Setting k to {n_samples - 1}.')
        k = n_samples - 1

    # Get terminal nodes (leaf IDs)
    # sklearn .apply() returns matrix (n_samples, n_trees)
    leafIDs = rf.apply(x) 
    
    # Create global unique leaf IDs for sparse matrix construction
    max_leaf = leafIDs.max() + 1 
    offsets = np.arange(n_trees) * max_leaf
    leafIDs_global = leafIDs + offsets 
    
    # Construct Sparse Matrix M
    # R uses column-major flattening logic (Fortran order)
    row_indices = np.tile(np.arange(n_samples), n_trees)
    col_indices = leafIDs_global.flatten(order='F') 
    data = np.ones(len(row_indices), dtype=int)
    
    # Shape: (n_samples, total_unique_leaves)
    M = sparse.csr_matrix((data, (row_indices, col_indices)), 
                          shape=(n_samples, int(leafIDs_global.max()) + 1))

    # Calculate Normalized Adjacency Matrix A
    leaf_sizes = np.array(M.sum(axis=0)).flatten()
    
    with np.errstate(divide='ignore'):
        leaf_weights = 1.0 / leaf_sizes
    leaf_weights[~np.isfinite(leaf_weights)] = 0.0 
    
    D_weights = sparse.diags(leaf_weights)
    M_norm = M @ D_weights
    
    # A = M_norm * M.T / n_trees
    A = (M_norm @ M.T) / n_trees
    
    # Spectral decomposition
    # k+1 because the first eigenvector is trivial (constant)
    vals, vecs = eigs(A, k=k+1, which='LM')
    
    # Sort eigenvalues descending
    idx = vals.argsort()[::-1] 
    vals = vals[idx]
    vecs = vecs[:, idx]
    
    # Discard the first trivial eigenvector/value
    e_val = np.real(vals[1:k+1])
    e_vec = np.real(vecs[:, 1:k+1])
    
    # Diffusion map Z calculation: sqrt(n) * V * lambda^t
    if k > 1:
        scale_factors = e_val ** stepsize
        Z = np.sqrt(n_samples) * (e_vec * scale_factors) 
    else:
        Z = np.sqrt(n_samples) * e_vec * (e_val ** stepsize)
        
    # Metadata Extraction (replicating R logic for numeric/factor details)
    colnames_x = x.columns.tolist()
    is_numeric = x.select_dtypes(include=[np.number]).columns
    
    meta_list = []
    lvls = {}
    
    for col in colnames_x:
        col_data = x[col]
        dtype_cls = str(col_data.dtype)
        
        if col in is_numeric:
            # Check for decimals (simple string len check)
            decimals = 0
            if col_data.dtype in [float, np.float32, np.float64]:
                 strs = col_data.astype(str)
                 if strs.str.contains(r'\.').any():
                     lens = strs.apply(lambda s: len(s.split('.')[1]) if '.' in s else 0)
                     decimals = lens.max()

            meta_list.append({
                'variable': col, 'class': dtype_cls, 'fctr': False,
                'decimals': decimals, 'mu': col_data.mean(),
                'min': col_data.min(), 'max': col_data.max()
            })
        else:
            # Factor logic
            mode_val = col_data.mode()[0]
            unique_vals = sorted(col_data.unique().astype(str))
            val_map = {v: i+1 for i, v in enumerate(unique_vals)}
            lvls[col] = pd.DataFrame({'variable': col, 'val': unique_vals, 
                                      'number': range(1, len(unique_vals)+1)})
            
            meta_list.append({
                'variable': col, 'class': dtype_cls, 'fctr': True,
                'decimals': np.nan, 'mu': val_map[str(mode_val)],
                'min': 0.5, 'max': len(unique_vals) + 0.5
            })

    metadata = pd.DataFrame(meta_list)
    
    # Leaf Sizes
    flat_leafs = leafIDs.flatten(order='F')
    flat_trees = np.tile(np.arange(1, n_trees+1), n_samples)
    sizes_df = pd.DataFrame({'tree': flat_trees, 'leaf': flat_leafs})
    sizes_df = sizes_df.groupby(['tree', 'leaf']).size().reset_index(name='leaf_size')
    
    meta = {'metadata': metadata, 'levels': lvls, 'input_class': str(type(x))}

    return EncodeResult(Z, A, e_vec, e_val, stepsize, leafIDs, sizes_df, meta)


def predict_encode(emap, rf, x):
    """
    Project test data into the forest embedding space (Nyström extension).
    
    Parameters:
    -----------
    emap : EncodeResult
        Result from the encode function.
    rf : sklearn.ensemble.RandomForest*
        Pre-trained random forest model.
    x : pd.DataFrame or np.ndarray
        Data to be embedded.
        
    Returns:
    --------
    np.ndarray matrix of embeddings
    """
    if not isinstance(x, pd.DataFrame):
        x = pd.DataFrame(x)

    tmp = emap.V
    n_trees = len(rf.estimators_)
    trn_n = tmp.shape[0]
    tst_n = x.shape[0]
    
    # Leaf IDs
    leafIDs_train = emap.leafIDs
    leafIDs_test = rf.apply(x)
    
    # Globalize IDs
    max_leaf = max(leafIDs_train.max(), leafIDs_test.max()) + 1
    offsets = np.arange(n_trees) * max_leaf
    
    leafIDs_global_train = leafIDs_train + offsets
    leafIDs_global_test = leafIDs_test + offsets
    
    # Flatten column-major
    flat_train = leafIDs_global_train.flatten(order='F')
    flat_test = leafIDs_global_test.flatten(order='F')
    
    # Map to sparse matrix indices
    all_indices = np.union1d(flat_train, flat_test)
    leaf_id_map_train = np.searchsorted(all_indices, flat_train)
    leaf_id_map_test = np.searchsorted(all_indices, flat_test)
    num_cols = len(all_indices)
    
    # Build M_train
    row_ind_train = np.tile(np.arange(trn_n), n_trees)
    M_train = sparse.csr_matrix((np.ones(len(row_ind_train)), (row_ind_train, leaf_id_map_train)), 
                                shape=(trn_n, num_cols))
    
    # Build M_test
    row_ind_test = np.tile(np.arange(tst_n), n_trees)
    M_test = sparse.csr_matrix((np.ones(len(row_ind_test)), (row_ind_test, leaf_id_map_test)), 
                               shape=(tst_n, num_cols))
    
    # Calculate Weights from Training Data
    leaf_sizes = np.array(M_train.sum(axis=0)).flatten()
    with np.errstate(divide='ignore'):
        leaf_weights = 1.0 / leaf_sizes
    leaf_weights[~np.isfinite(leaf_weights)] = 0.0
    
    # Normalize Test Matrix
    M_test_norm = M_test @ sparse.diags(leaf_weights)
    
    # Affinity Matrix A0 (test x train)
    A0 = (M_test_norm @ M_train.T) / n_trees
    
    # Nystrom Extension: Z0 = A0 * Z * (1/lambda)
    inv_lambda = 1.0 / emap.lambda_
    inv_lambda[~np.isfinite(inv_lambda)] = 0.0
    
    Z0 = A0 @ emap.Z
    Z0 = Z0 * inv_lambda # Broadcasting scales columns by 1/lambda
    
    return Z0