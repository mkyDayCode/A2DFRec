import numpy as np
import argparse
from pathlib import Path

def compute_kernel_bias(vecs):
    """
    Compute the transform matrix (kernel) and bias required for whitening,
    following the Bert-whitening implementation.
    """
    # 1. Compute the mean for centering
    mu = vecs.mean(axis=0, keepdims=True)
    
    # 2. Compute the covariance matrix
    cov = np.cov(vecs.T)
    
    # 3. Singular value decomposition
    u, s, vh = np.linalg.svd(cov)
    
    # 4. Build the whitening transform matrix W = U * (S^(-1/2))
    # Add a tiny value to avoid division by zero
    W = np.dot(u, np.diag(1.0 / np.sqrt(s + 1e-8)))
    
    return W, -mu

def transform_and_normalize(vecs, kernel, bias):
    """
    Apply the whitening transform and normalize
    """
    # Apply centering and multiply by the transform matrix
    vecs = (vecs + bias).dot(kernel)
    return vecs

def main():
    parser = argparse.ArgumentParser(description="Apply Bert-whitening to embeddings")
    parser.add_argument("--input", type=str, required=True, help="Path to input .npy file")
    parser.add_argument("--output", type=str, required=True, help="Path to output .npy file")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Loading embeddings from {input_path}...")
    vecs = np.load(input_path).astype(np.float32)
    print(f"Original shape: {vecs.shape}")

    # Compute whitening parameters
    print("Computing whitening kernel and bias...")
    kernel, bias = compute_kernel_bias(vecs)
    
    # Apply whitening
    print("Applying transformation...")
    whitened_vecs = transform_and_normalize(vecs, kernel, bias)

    # Ensure the output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save the results
    np.save(output_path, whitened_vecs.astype(np.float32))
    print(f"Whitened shape: {whitened_vecs.shape}")
    print(f"Saved whitened embeddings to {output_path}")

if __name__ == "__main__":
    main()
