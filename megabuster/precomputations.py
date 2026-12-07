import os, time
import logging
import numpy as np
import jax
import jax.numpy as jnp
import scipy
import healpy as hp
from scipy.sparse import csr_matrix
from opt_einsum import contract
from tqdm import tqdm

logger = logging.getLogger(__name__)

__all__ = [
    'save_obsmat_precomputation',
    'save_obsmat_precomputation_masked',
    'compute_eigenspectrum_from_matrices',
]


def save_obsmat_precomputation(list_path_obsmat_input, list_path_obsmat_output):
    for i, path_obsmat in enumerate(list_path_obsmat_input):
        
        if path_obsmat is None:
            logger.warning(f"## Path {path_obsmat} is None, skipping computation.")
            continue

        add_ = ''
        if not str(path_obsmat).endswith('.npz'):
            add_ = '.npz'
        
        path_output = str(list_path_obsmat_output[i])
        logger.info(f"Loading obsmat from path {path_obsmat}")

        if os.path.exists(path_output + "_data.npy") and os.path.exists(path_output + "_row_indices.npy") and os.path.exists(path_output + "_column_indices.npy"):
            logger.warning(f"## Files {path_output}_data.npy, {path_output}_row_indices.npy, {path_output}_column_indices.npy already exist, skipping computation.")
            continue
        
        sparse_matrix = scipy.sparse.load_npz(str(path_obsmat)+add_)

        row_indices, column_indices, data = scipy.sparse.find(sparse_matrix)

        logger.info(f"Saving to {path_output}_data.npy, {path_output}_row_indices.npy, {path_output}_column_indices.npy")

    
        
        np.save(path_output + "_data.npy", data)
        np.save(path_output + "_row_indices.npy", row_indices)
        np.save(path_output + "_column_indices.npy", column_indices)

def save_obsmat_precomputation_masked(
    list_path_obsmat_input, 
    list_path_obsmat_output,
    mask_ring=None,
):

    if mask_ring is not None:
        mask_nest = hp.reorder(mask_ring, r2n=True)

        mask_nest_x3 = np.array([mask_nest,mask_nest,mask_nest]).flatten()

        mask_diag = scipy.sparse.diags(mask_nest_x3)

    for i, path_obsmat in enumerate(list_path_obsmat_input):
        
        if path_obsmat is None:
            logger.warning(f"## Path {path_obsmat} is None, skipping computation.")
            continue

        add_ = ''
        if not str(path_obsmat).endswith('.npz'):
            add_ = '.npz'
        
        path_output = str(list_path_obsmat_output[i])
        logger.info(f"Loading obsmat from path {path_obsmat}")

        if os.path.exists(path_output + "_data.npy") and os.path.exists(path_output + "_row_indices.npy") and os.path.exists(path_output + "_column_indices.npy"):
            logger.warning(f"## Files {path_output}_data.npy, {path_output}_row_indices.npy, {path_output}_column_indices.npy already exist, skipping computation.")
            continue
        
        sparse_matrix = scipy.sparse.load_npz(str(path_obsmat)+add_)

        if mask_ring is not None:
            masked_obsmat = mask_diag @ sparse_matrix @ mask_diag
        else:
            masked_obsmat = sparse_matrix

        row_indices, column_indices, data = scipy.sparse.find(masked_obsmat)

        logger.info(f"Saving to {path_output}_data.npy, {path_output}_row_indices.npy, {path_output}_column_indices.npy")

    
        
        np.save(path_output + "_data.npy", data)
        np.save(path_output + "_row_indices.npy", row_indices)
        np.save(path_output + "_column_indices.npy", column_indices)


def compute_eigenspectrum_from_matrices(
    list_scipy_obsmat_masked, 
    inverse_noisecov_QU_ring, 
    mask_B_nest, 
    path_output,
    list_name_output,
    threshold=1e-20,
    indices_freq_not_filtered=None
):
    """ Compute the eigenspectrum of the matrices O^T N^{-1} O for each frequency,
    where O is the observation matrix and N is the noise covariance matrix.
    The matrices are computed only on the pixels where the mask is non-zero.
    """

    n_freq = len(list_scipy_obsmat_masked)
    assert len(list_name_output) == n_freq, "The list of output names must have the same length as the list of observation matrices."

    n_pix_masked = mask_B_nest[mask_B_nest != 0].size

    nstokes = inverse_noisecov_QU_ring.shape[1]

    if indices_freq_not_filtered is not None:
        assert np.isin(indices_freq_not_filtered, np.arange(n_freq)).all(), "The indices of frequencies not filtered must be in the range of the number of frequencies."

        logger.warning(f"Not computing eigenspectra for frequencies indices {indices_freq_not_filtered}, corresponding to name outputs {[list_name_output[i] for i in indices_freq_not_filtered]} ")
    else:
        indices_freq_not_filtered = []

    eigh_jitted = jax.jit(jax.numpy.linalg.eigh, static_argnames=['UPLO', 'symmetrize_input'])
    for idx_freq in range(n_freq):
        if path_output is not None and list_name_output[idx_freq] is not None:
            path_save = path_output+str(list_name_output[idx_freq])
            if not path_save.endswith('.npz'):
                path_save += '.npz'
            if os.path.exists(path_save):
                logger.warning(f"## File {path_save} already exists, skipping computation.")
                continue
        else:
            logger.warning(f"## Path {path_output} or name {list_name_output[idx_freq]} is None, skipping computation.")
            path_save = None
        
        
        invN_nested = hp.reorder(inverse_noisecov_QU_ring[idx_freq], r2n=True)[...,mask_B_nest!=0].ravel()

        if idx_freq in indices_freq_not_filtered:
            logger.warning(f"Skipping computation for frequency index {idx_freq} as it is in the list of frequencies not filtered, storing instead N^-1 (diagonal).")

            if path_save is None:
                logger.warning(f"## Path {path_save} is None, skipping storing.")
                continue

            
            logger.info(f"Saving to: {path_save}")
            # eigvals = np.ones(nstokes * n_pix_masked)
            eigvals = np.asarray(invN_nested)
            eigvecs = np.eye(nstokes * n_pix_masked)

            jnp.savez(path_save, eigvals=eigvals, eigvecs=eigvecs)
            continue

        obsmat_array = jnp.array(list_scipy_obsmat_masked[idx_freq].todense())

        

        time_start = time.time()
        array_to_eigen = contract(
            'ab,b,bc->ac', 
            obsmat_array.T, 
            invN_nested,
            obsmat_array
        )

        array_to_eigen.block_until_ready()
        logger.info(f"Finish computation in {time.time()-time_start:.2f} seconds")
        
        logger.info("Starting eigenvalue decomp")
        eigvals, eigvecs = eigh_jitted(array_to_eigen)
        eigvals.block_until_ready()
        logger.info("Finishing eigenvalue decomp")
        logger.info(f'--- {jnp.min(eigvals)} {jnp.max(eigvals)} {jnp.mean(eigvals)} {jnp.std(eigvals)}')
        assert jnp.all(eigvals >= threshold), f"Negative eigenvalues found in the eigenspectrum of frequency {idx_freq}. The matrices are not positive semi-definitewith minimum eigenvalue: {jnp.min(eigvals)}, which can lead to numerical instabilities."

        logger.info(f"Saving to: {path_save}")
        jnp.savez(path_save, eigvals=eigvals, eigvecs=eigvecs)
