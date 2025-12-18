import numpy as np
import pandas as pd
from scipy import sparse
from joblib import Parallel, delayed
from pygam import LinearGAM, s
import warnings
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA

def prep_x(x, to_numeric=None, to_factor=None, default=5):
    """
    Preprocess input data.
    
    Parameters
    ----------
    x : pd.DataFrame
        Input dataframe.
    to_numeric : list, optional
        List of column names to force convert to numeric.
    to_factor : list, optional
        List of column names to force convert to categorical.
    default : int
        Threshold for unique values to decide between numeric and factor for integers - 
        equal or less values than this default will cause the integer to be converted into a category
        
    Returns
    -------
    dict
        Contains 'x' (processed DataFrame), 'to_numeric' (list), and 'to_factor' (list).
    """
    # Ensure input is a DataFrame
    x = x.copy() if isinstance(x, pd.DataFrame) else pd.DataFrame(x)
    
    # Identify column types
    idx_char = x.select_dtypes(include=['object', 'string']).columns
    idx_bool = x.select_dtypes(include=['bool']).columns
    idx_int = x.select_dtypes(include=['int', 'int64', 'int32']).columns

    # 1. Convert object/string to category
    if len(idx_char) > 0:
        for col in idx_char:
            x[col] = x[col].astype('category')

    # 2. Convert bool to category
    if len(idx_bool) > 0:
        for col in idx_bool:
            x[col] = x[col].astype('category')

    # 3. Handle Integers
    detected_numeric = []
    detected_factor = []
    
    if len(idx_int) > 0:
        # Determine which integers should be numeric
        if to_numeric is None:
            # Check uniqueness threshold
            is_high_cardinality = x[idx_int].nunique() > default
            detected_numeric = idx_int[is_high_cardinality].tolist()
        else:
            # Intersect provided list with actual int columns
            detected_numeric = [c for c in to_numeric if c in idx_int]

        # Determine which integers should be factors
        if to_factor is None:
            # Check uniqueness threshold (inverse of above logic roughly)
            is_low_cardinality = x[idx_int].nunique() < 6
            detected_factor = idx_int[is_low_cardinality].tolist()
        else:
            detected_factor = [c for c in to_factor if c in idx_int]

        # Apply Numeric conversions
        if detected_numeric:
            warnings.warn(f'Recoding integers with more than {default} unique values as numeric. '
                          'To override, explicitly code these variables as categories.')
            for col in detected_numeric:
                x[col] = pd.to_numeric(x[col])

        # Apply Factor conversions
        if detected_factor:
            warnings.warn(f'Recoding integers with fewer than {default + 1} unique values as ordered categories. '
                          'To override, explicitly code these variables as numeric.')
            for col in detected_factor:
                # Create ordered categorical
                levels = sorted(x[col].unique())
                x[col] = pd.Categorical(x[col], categories=levels, ordered=True)

    return {
        'x': x,
        'to_numeric': detected_numeric,
        'to_factor': detected_factor
    }


def post_x(x, meta, round_vals=True):
    """
    Post-process data to restore original structure.
    
    Parameters
    ----------
    x : pd.DataFrame or np.ndarray
        Input data.
    meta : dict
        - Metadata dictionary containing 'input_class', 'levels', and 'metadata' (DataFrame).
        - The 'metadata' df inside `meta` must contain columns: ['variable', 'class', 'decimals'].
    round_vals : bool
        Bool dictacting whether to round continuous variables in output data.
        
    Returns
    -------
    pd.DataFrame or np.ndarray
    """
    # Ensure x is a DataFrame for processing
    if not isinstance(x, pd.DataFrame):
        x = pd.DataFrame(x, columns=meta['metadata']['variable'])
        
    input_class = meta.get('input_class', ['pd.DataFrame'])
    lvls = meta.get('levels', {}) # Dict of {col_name: [levels...]}
    meta_df = meta['metadata']
    
    # Filter metadata for columns present in x
    meta_tmp = meta_df[meta_df['variable'].isin(x.columns)].set_index('variable')
    
    # Reorder columns to match metadata order
    common_cols = [c for c in meta_df['variable'] if c in x.columns]
    x = x[common_cols]

    # Helper indices
    idx_numeric = meta_tmp.index[meta_tmp['class'] == 'numeric']
    idx_factor = meta_tmp.index[meta_tmp['class'] == 'factor']
    idx_ordered = meta_tmp.index[meta_tmp['class'].str.contains('ordered')]
    idx_logical = meta_tmp.index[meta_tmp['class'] == 'logical']
    idx_integer = meta_tmp.index[meta_tmp['class'] == 'integer']

    # Recode Numeric
    if len(idx_numeric) > 0 and round_vals:
        for col in idx_numeric:
            decimals = meta_tmp.loc[col, 'decimals']
            x[col] = x[col].astype(float).round(int(decimals))

    # Recode Factors
    if len(idx_factor) > 0:
        for col in idx_factor:
            if col in lvls:
                x[col] = pd.Categorical(x[col], categories=lvls[col], ordered=False)

    # Recode Ordered Factors
    if len(idx_ordered) > 0:
        for col in idx_ordered:
            if col in lvls:
                x[col] = pd.Categorical(x[col], categories=lvls[col], ordered=True)

    # Recode Logical
    if len(idx_logical) > 0:
        for col in idx_logical:
            x[col] = x[col].astype(bool)

    # Recode Integers
    if len(idx_integer) > 0:
        for col in idx_integer:
            if pd.api.types.is_numeric_dtype(x[col]):
                if round_vals:
                    x[col] = x[col].round().astype(int)
                else:
                    x[col] = x[col].astype(int)
            else:
                # If it came back as string/obj, try converting
                x[col] = pd.to_numeric(x[col]).astype(int)

    # Export 
    if 'pd.DataFrame' in input_class or 'tbl_df' in input_class:
        return x
    elif 'matrix' in input_class or 'np.ndarray' in input_class:
        return x.to_numpy()
    
    return x


def sparsify(emap, A0, parallel=True, n_jobs=-1):
    """
    Apply adaptive sparsity thresholds to match the relative sparsity of the original
    adjacency matrix.
    
    Parameters
    ----------
    emap : Embeddings object
        Contains 'z', 'lambda', 'v', 'd' (degrees), 'A' (adjacency).
    A0 : scipy.sparse.csr_matrix
        Adjacency matrix for test samples.
    parallel : bool
        Compute in parallel?
    n_jobs : int
        Number of cores to use if parallel=True.
        
    Returns
    -------
    scipy.sparse.csr_matrix
        Sparsified A0.
    """
    
    z = emap['z']
    n = z.shape[0]
    m = A0.shape[0]

    # 1. Estimate training adjacency matrix (L_hat reconstruction)
    # L_hat = z * diag(sqrt(lambda)) * v.T
    # Note: Ensure emap['lambda'] is 1D array
    sqrt_lambda = np.sqrt(emap['lambda'])
    L_hat = z @ np.diag(sqrt_lambda) @ emap['v'].T
    
    # Clip negatives
    L_hat[L_hat < 0] = 0
    L_hat = sparse.csr_matrix(L_hat)
    
    # Calculate A_hat
    # R logic: d_old <- 1 / emap$d
    # R logic: A_hat <- t(L_hat * d_mat) where d_mat rows are d_old
    d_old = 1.0 / emap['d']
    
    # Broadcasting in Python: L_hat * d_old.reshape(1, -1) multiplies columns by d_old
    # R's "byrow=TRUE" with rep(d_old, n) means every row is d_old.
    # So element (i, j) is multiplied by d_old[j]. This matches Python broadcasting on axis 1.
    A_hat_step1 = L_hat.multiply(d_old.reshape(1, -1)) # multiply is element-wise for sparse
    A_hat = A_hat_step1.T
    
    # Calculate d_hat and normalize again
    # R: d_hat <- colSums(A_hat)
    d_hat = np.array(A_hat.sum(axis=0)).flatten()
    
    # R: A_hat <- t(A_hat * d_mat_new)
    A_hat = A_hat.multiply(d_hat.reshape(1, -1)).T
    
    # diag(A_hat) <- 0
    A_hat.setdiag(0)
    A_hat.eliminate_zeros()

    # 2. Fit Cubic Spline (GAM)
    # Calculate true (k) vs estimated (k_hat) neighbors
    k_true = np.array(emap['A'].sum(axis=1)).flatten() # True degrees
    k_hat_train = np.array(A_hat.sum(axis=1)).flatten()
    
    df_train = pd.DataFrame({'k': k_true, 'k_hat': k_hat_train})
    
    # Fit GAM: k ~ s(k_hat)
    # n_splines=10 is a default, might need tuning to match R's 'cs' exactly
    gam = LinearGAM(s(0, spline_order=3)).fit(df_train[['k_hat']], df_train['k'])

    # 3. Predict neighbors for A0
    # Calculate k_hat for test set A0
    # R code does this via loop/parallel, but sparse matrix sum is fast enough in Python
    k_hat_test = np.array(A0.sum(axis=1)).flatten()
    
    # Predict sp_hat (sparsity threshold)
    preds = gam.predict(k_hat_test)
    sp_hat = 1 - (preds / n)
    
    # Clip predictions to [0, 1]
    sp_hat = np.clip(sp_hat, 0, 1)

    # 4. Zero out entries below adaptive thresholds
    # We define a function to process each row
    def zero_out_row(i):
        row = A0.getrow(i).toarray().flatten()
        if np.all(row == 0):
            return row
            
        # R's quantile type=7 (default) vs numpy (linear) is slightly different 
        # but usually negligible for this purpose.
        thresh = np.quantile(row, sp_hat[i])
        
        # Zero out elements below threshold
        row[row < thresh] = 0
        return sparse.csr_matrix(row)

    if parallel:
        results = Parallel(n_jobs=n_jobs)(delayed(zero_out_row)(i) for i in range(m))
        out = sparse.vstack(results)
    else:
        results = [zero_out_row(i) for i in range(m)]
        out = sparse.vstack(results)

    return out

# Coming up with something to encode data so that we can order stuff like ranger
# But strictly speaking, we don't need this, just that one-hot-encoding will make things slower
class OrderEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, column_names, task = 'classification'):
        self.column_names = column_names
        self.task = task
        self.mappings_ = {}
        self.global_fallback_ = {}
    
    def fit(self, X, y):
        X_df = pd.DataFrame(X)
        y_ser = pd.Series(y)
        unique_classes = np.unique(y_ser)

        for col in self.column_names:
            df = pd.DataFrame({col: X_df[col], 'target': y_ser})

            if self.task == 'regression':
                order_map = df.groupby(col)['target'].mean().sort_values().index
                self.global_fallback_[col] = len(order_map)/2

            elif self.task == 'classification' and len(unique_classes) > 2:
                second_class = unique_classes[1]
                order_map = (df.groupby(col)['target']
                             .apply(lambda x: (x == second_class).mean()
                                    .sort_values().index))
                self.global_fallback_[col] = len(order_map)/2

            elif self.task == 'classification' and len(unique_classes) > 2:
                contingency_table = pd.crosstab(df[col], df['target'])
                prob_table = contingency_table.div(contingency_table.sum(axis = 1))

                prob_table = prob_table.fillna(0)

                pca = PCA(n_components=1)
                pc1_values = pca.fit_transform(prob_table)
                order_series = pd.Series(pc1_values.flatten(), index=prob_table.index)
                order_map = order_series.sort_values().index
                self.global_fallback_[col] = len(order_map) / 2

            self.mappings_[col] = {cat: i for i, cat in enumerate(order_map, 1)}

        return self
    
    def transform(self, X):
        X_copy = pd.DataFrame(X).copy()
        for col in self.column_names:
            X_copy[col] = X_copy[col].map(self.mappings_[col]).fillna(self.global_fallback_[col])