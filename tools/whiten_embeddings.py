import numpy as np
import argparse
from pathlib import Path

def compute_kernel_bias(vecs):
    """
    计算白化所需的变换矩阵（kernel）和偏置（bias）
    基于 Bert-whitening 的实现方式
    """
    # 1. 计算均值，用于中心化
    mu = vecs.mean(axis=0, keepdims=True)
    
    # 2. 计算协方差矩阵
    cov = np.cov(vecs.T)
    
    # 3. 奇异值分解
    u, s, vh = np.linalg.svd(cov)
    
    # 4. 构建白化变换矩阵 W = U * (S^(-1/2))
    # 加上一个极小的值避免除以0
    W = np.dot(u, np.diag(1.0 / np.sqrt(s + 1e-8)))
    
    return W, -mu

def transform_and_normalize(vecs, kernel, bias):
    """
    应用白化变换，并归一化
    """
    # 应用中心化并乘以变换矩阵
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

    # 计算白化参数
    print("Computing whitening kernel and bias...")
    kernel, bias = compute_kernel_bias(vecs)
    
    # 应用白化
    print("Applying transformation...")
    whitened_vecs = transform_and_normalize(vecs, kernel, bias)

    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存结果
    np.save(output_path, whitened_vecs.astype(np.float32))
    print(f"Whitened shape: {whitened_vecs.shape}")
    print(f"Saved whitened embeddings to {output_path}")

if __name__ == "__main__":
    main()
