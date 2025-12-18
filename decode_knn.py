import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from joblib import Parallel, delayed

def decode_knn(rf, emap, z, x_tilde=None, k=5, n_jobs=1):
    """
    Maps the low-dimensional embedding back to the input space via iterative k-nearest neighbors.
    
    Parameters:
    -----------
    rf : sklearn.ensemble.RandomForest*
        Pre-trained random forest object.
    emap : EncodeResult
        Spectral embedding object from encode().
    z : np.ndarray
        Matrix of embedded data to map back to input space.
    x_tilde : pd.DataFrame, optional
        Pre-computed reconstructions for training data. If None, calculated internally.
    k : int
        Number of nearest neighbors.
    n_jobs : int
        Number of parallel jobs for KNN and reconstruction.
        
    Returns:
    --------
    dict containing 'x_hat' (reconstructed dataframe) and 'x_tilde' (reference reconstructions)
    """
    
    # Compute nearest neighbors in embedding space
    nbrs_model = NearestNeighbors(n_neighbors=k, algorithm='auto', n_jobs=n_jobs)
    nbrs_model.fit(emap.Z)
    dists, indices = nbrs_model.kneighbors(z)
    
    # Compute Inverse Distance Weights
    with np.errstate(divide='ignore'):
        weights = 1.0 / dists
    # infinite weights  
    inf_mask = ~np.isfinite(weights)
    if inf_mask.any():
        weights[inf_mask] = 1.0
        weights[~inf_mask] = 0.0
        row_sums = weights.sum(axis=1)[:, np.newaxis]
        weights /= row_sums
    else:
        row_sums = weights.sum(axis=1)[:, np.newaxis]
        weights /= row_sums
        
    # optionally reconstruct the training points that were selected as neighbors
    # from leaf bounds
    unique_neighbor_ids = np.unique(indices)
    
    if x_tilde is None:
        x_tilde_df = train_decoder(rf, emap, neighbors=unique_neighbor_ids, n_jobs=n_jobs)
    else:
        x_tilde_df = x_tilde
        if len(x_tilde_df) != len(emap.leafIDs):
             raise ValueError("When providing x_tilde, len(x_tilde) must match len(emap.leafIDs).")
        # Ensure we can access by integer index if not already
        x_tilde_df = x_tilde_df.iloc[unique_neighbor_ids].copy()
    # id mapping
    id_map = {global_id: loc for loc, global_id in enumerate(unique_neighbor_ids)}
    
    # Map the (m, k) indices matrix to local positions in x_tilde_df
    # We use a vectorized lookup
    vectorized_map = np.vectorize(id_map.get)
    local_indices = vectorized_map(indices)

    # take most likely label or weighted mean of outcomes
    meta = emap.meta['metadata']
    out_df = pd.DataFrame(index=range(z.shape[0]), columns=meta['variable'])
    
    num_vars = meta[~meta['fctr']]['variable'].tolist()
    cat_vars = meta[meta['fctr']]['variable'].tolist()
    

    if num_vars:
        vals = x_tilde_df[num_vars].values[local_indices]
        
        w_expanded = weights[:, :, np.newaxis]
        weighted_means = (vals * w_expanded).sum(axis=1)
        out_df[num_vars] = weighted_means
    if cat_vars:
        for col in cat_vars:
            vals = x_tilde_df[col].values[local_indices]
            # Helper function for weighted mode
            out_df[col] = _batch_weighted_mode(vals, weights)
            
            
    return {'x_hat': out_df, 'x_tilde': x_tilde_df if x_tilde is None else x_tilde}


def train_decoder(rf, emap, neighbors=None, null_value=None, n_jobs=1):
    """
    Rebuilds training data using the eForest algorithm (intersection of leaf bounds).
    
    Parameters:
    -----------
    rf : sklearn forest
    emap : EncodeResult
    neighbors : array-like, optional
        Indices of observations to reconstruct. If None, reconstructs all.
    null_value : float, optional
        Value to use for uninformative features.
        
    Returns:
    --------
    pd.DataFrame of reconstructed samples.
    """
    # eforest algorithm
    n_samples_total = len(emap.leafIDs)
    
    if neighbors is None:
        neighbors = np.arange(n_samples_total)
    else:
        neighbors = np.unique(neighbors)
        
    n_neighbors = len(neighbors)
    n_features = rf.n_features_in_

    meta = emap.meta['metadata']
    col_names = meta['variable'].tolist()
    
    # init bounds and tighten
    final_lb = np.full((n_neighbors, n_features), -np.inf)
    final_ub = np.full((n_neighbors, n_features), np.inf)
    
    def process_tree_batch(tree_indices):
        batch_lb = np.full((n_neighbors, n_features), -np.inf)
        batch_ub = np.full((n_neighbors, n_features), np.inf)
        
        for t_idx in tree_indices:
            tree = rf.estimators_[t_idx].tree_
            
            leaf_bounds = _get_tree_leaf_bounds(tree, n_features)
            
            node_ids = emap.leafIDs[neighbors, t_idx]
            
            max_node = tree.node_count
            lb_lookup = np.zeros((max_node, n_features))
            ub_lookup = np.zeros((max_node, n_features))
            # Fill default global bounds (min/max of data)
            
            for lid, (l, u) in leaf_bounds.items():
                lb_lookup[lid] = l
                ub_lookup[lid] = u
                
            # Vectorized lookup
            current_lb = lb_lookup[node_ids]
            current_ub = ub_lookup[node_ids]
            
            # Update batch bounds (Tighten)
            batch_lb = np.maximum(batch_lb, current_lb)
            batch_ub = np.minimum(batch_ub, current_ub)
            
        return batch_lb, batch_ub

    # Parallelize over trees
    n_trees = len(rf.estimators_)
    chunk_size = max(1, n_trees // n_jobs)
    chunks = [range(i, min(i + chunk_size, n_trees)) for i in range(0, n_trees, chunk_size)]
    
    results = Parallel(n_jobs=n_jobs)(delayed(process_tree_batch)(chunk) for chunk in chunks)
    
    # Merge results
    for b_lb, b_ub in results:
        final_lb = np.maximum(final_lb, b_lb)
        final_ub = np.minimum(final_ub, b_ub)
        
    # Uninformative Features
    global_mins = meta.set_index('variable').reindex(col_names)['min'].values
    global_maxs = meta.set_index('variable').reindex(col_names)['max'].values
    
    final_lb = np.where(np.isneginf(final_lb), global_mins, final_lb)
    final_ub = np.where(np.isposinf(final_ub), global_maxs, final_ub)
    
    # uniform sampling
    reconstructed = np.random.uniform(final_lb, final_ub)
    df = pd.DataFrame(reconstructed, columns=col_names)
    
    # Handle Categoricals
    
    fctr_rows = meta[meta['fctr']]
    if not fctr_rows.empty:
        levels = emap.meta['levels'] # Dict of DataFrames
        
        for _, row in fctr_rows.iterrows():
            col = row['variable']
            
            # Round the sampled float to nearest integer
            df[col] = df[col].round().astype(int)
            
            # Map back to string levels
            if col in levels:
                lvl_df = levels[col] 
                mapper = dict(zip(lvl_df['number'], lvl_df['val']))
                df[col] = df[col].map(mapper)
                
    return df


def _get_tree_leaf_bounds(tree, n_features):
    """
    Traverses a single sklearn tree and returns bounds for every leaf.
    """
    left = tree.children_left
    right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    
    leaf_bounds = {}
    
    # Stack: (node_id, lower_bounds, upper_bounds)
    # Init with -inf, inf
    stack = [(0, np.full(n_features, -np.inf), np.full(n_features, np.inf))]
    
    while stack:
        node_id, lb, ub = stack.pop()
        
        if left[node_id] != -1: # Internal Node
            f = feature[node_id]
            th = threshold[node_id]
            
            # Left Child (<= threshold)
            # Update Upper Bound
            ub_left = ub.copy()
            # If current UB is inf, set to th. Else min(current, th)
            ub_left[f] = min(ub_left[f], th)
            stack.append((left[node_id], lb.copy(), ub_left))
            
            # Right Child (> threshold)
            # Update Lower Bound
            lb_right = lb.copy()
            lb_right[f] = max(lb_right[f], th)
            stack.append((right[node_id], lb_right, ub.copy()))
            
        else: # Leaf Node
            leaf_bounds[node_id] = (lb, ub)
            
    return leaf_bounds


def _batch_weighted_mode(values, weights):
    """
    Computes weighted mode for each row.
    values: (m, k)
    weights: (m, k)
    """
    m, k = values.shape
    modes = np.empty(m, dtype=object)
    
    # While Python loops are slow, for categorical aggregations 
    # finding a vectorized "weighted mode" on strings is complex.
    # We use a loop with optimization for common cases.
    
    for i in range(m):
        row_vals = values[i]
        row_w = weights[i]
        
        # Get unique values and sum weights
        uniques = np.unique(row_vals)
        if len(uniques) == 1:
            modes[i] = uniques[0]
            continue
            
        best_val = None
        max_w = -1.0
        
        for u in uniques:
            # Sum weights where val == u
            w_sum = row_w[row_vals == u].sum()
            if w_sum > max_w:
                max_w = w_sum
                best_val = u
        modes[i] = best_val
        
    return modes