import numpy as np
import pandas as pd
from scipy import sparse
from joblib import Parallel, delayed
from pygam import LinearGAM, s
import warnings
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

def prep_x(x, default=5,  preprocessing_meta = None):
    """
    Preprocess input data.
    
    Parameters
    ----------
    x : pd.DataFrame
        Input dataframe.
    to_numeric : list, optional
        List of column names to force convert to numeric, if None then these are selected according to default.
    to_categorical : list, optional
        List of column names to force convert to categorical, if None then these are selected according to default.
    default : int
        Threshold for unique values to decide between numeric and factor for integers - 
        equal or less values than this default will cause the integer to be converted into a category
        
    Returns
    -------
    dict
        Contains 'x' (processed DataFrame), 'to_numeric' (list), and 'to_categorical' (list).
    """
    x = x.copy()
    idx_char = x.select_dtypes(include = ['object', 'string']).columns
    idx_numeric = x.select_dtypes(include = 'number').columns
    idx_bool = x.select_dtypes(include = 'bool').columns

    if len(idx_char) > 0:
        for col in idx_char:
            x[col] = x[col].astype('category')
    
    if len(idx_bool) > 0:
        for col in idx_bool:
            x[col] = x[col].astype('category')

    unsupported = x.columns.difference(idx_char.union(idx_numeric).union(idx_bool))
    if not unsupported.empty:
        raise TypeError(f"Unhandled columns: {unsupported}. prep_x can only handle columns of type object, string, number and bool (in particular, no datetime).")
    
    is_test = preprocessing_meta is not None
    to_numeric = []
    to_categorical = []

    if is_test:
        to_numeric = preprocessing_meta['to_numeric']
        to_categorical = preprocessing_meta['to_categorical']
        
    else:
        if len(idx_numeric) > 0:
            to_numeric = idx_numeric[x[idx_numeric].nunique() > default].tolist()
            to_categorical = idx_numeric[x[idx_numeric].nunique() < default].tolist()
        
    if to_numeric:
        if not is_test:
            warnings.warn(f'Recoding integers with more than {default} unique values as numeric. '
                          'To override, explicitly code these variables as categories.')
        for col in to_numeric:
            x[col] = pd.to_numeric(x[col])

    
    if to_categorical:
        if is_test:
            ordinal_encoder = preprocessing_meta['ordinal_encoder']
            x[to_categorical] = ordinal_encoder.transform(x[to_categorical])
        else:
            ordinal_encoder = OrdinalEncoder(handle_unknown='error')
            x[to_categorical] = ordinal_encoder.fit_transform(x[to_categorical])
    else:
        ordinal_encoder = None

    cols_to_onehot = idx_char.union(idx_bool)
    cols_to_onehot = [c for c in cols_to_onehot if c in x.columns]

    if cols_to_onehot:
        if is_test:
            onehot_encoder = preprocessing_meta['onehot_encoder']
            ohe_data = onehot_encoder.transform(x[cols_to_onehot])
        else:
            onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            ohe_data = onehot_encoder.fit_transform(x[cols_to_onehot])
        feature_names = onehot_encoder.get_feature_names_out(cols_to_onehot)
        ohe_df = pd.DataFrame(ohe_data, columns = feature_names, index = x.index)

        x = x.drop(columns=cols_to_onehot)
        x = pd.concat([x, ohe_df], axis = 1)
    else:
        onehot_encoder = None
    preprocessing_meta = {
        'to_numeric': to_numeric,
        'to_categorical': to_categorical,
        'ordinal_encoder': ordinal_encoder,
        'onehot_encoder': onehot_encoder
    }
    return x, preprocessing_meta


def post_x(x, meta, round_vals = True):
        """
    Post-process data to restore original structure.
    
    Parameters
    ----------
    x : pd.DataFrame or np.ndarray
        Input data.
    meta : dict
        - Metadata dictionary containing 'input_class', 'levels', and 'metadata' (DataFrame).
        - The 'metadata' df inside `meta` must contain columns: ['', 'class', 'decimals'].
    round_vals : bool
        Bool dictacting whether to round continuous variables in output data.
        
    Returns
    -------
    pd.DataFrame 
    """