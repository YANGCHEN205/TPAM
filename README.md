
# Tensor Polynomial Additive Models (TPAM)

A PyTorch implementation of **Tensor Polynomial Additive Models (TPAM)**, based on the paper:

**“Tensor Polynomial Additive Models”**
*JiaNi Liu, Yang Chen, RuiTuo Wu, Ce Zhu*

---

## Overview

Tensor Polynomial Additive Models (TPAM) introduce a novel framework that combines:

- **Multi-linear tensor decomposition**
- **Higher-order polynomial expansions**
- **Additive modeling strategies**

This approach enables **low-rank parameterization**, **theoretical interpretability**, and **efficient computation** for high-dimensional visual data. By generalizing classical additive models (e.g., GAMs, SPAM, VSAPM) into the **tensor domain**, TPAM achieves scalable and expressive modeling for image data.

---

## Key Contributions

1. **Tensor Polynomial Additive Operator**A novel polynomial construction with:

   - Tri-factorized tensor mappings
   - Controlled expansion degree
   - Additive accumulation across polynomial orders
2. **Low-Rank Tensor Factorization**Each polynomial term is parameterized using:

   - Three learnable matrices for mode-1, mode-2, and mode-3 tensor unfolding
   - Rank constraints to control model complexity
   - Optional orthogonality regularization
3. **Efficient Training for Vision Tasks**

   - GPU-accelerated einsum-based computation
   - Support for dropout and geometric-mean normalization
   - Compatibility with CIFAR-10 and other image datasets

---

## Repository Structure

```

│   README.md                          # Project documentation
│   Tensor_Polynomial_Additive_Mode_IJCV.pdf  # Paper reference
│
├── experiments/
│       vector_mnist.ipynb             # Experiment notebook for vectorized MNIST
│
├── image/
│   └── README/
│           1765540169057.png          # Supporting image 1
│           1765540201894.png          # Supporting image 2
│
└── model/
        spam-linear.py                 # Linear SPAM implementation
        spam-matrix.py                 # Matrix SPAM implementation
        spam-tensor.py                 # Tensor SPAM implementation
```

---

## Installation

To install the required dependencies, run:

```bash
pip install torch torchvision openpyxl fvcore matplotlib numpy
```

---

## Quick Start

### Training

To train the model on a dataset (e.g., MNIST), use the following command:

```bash
python model/spam-tensor.py --dataset mnist --rank_list 50 700 --weight_decay 1e-7
```

### Evaluation

To evaluate a trained model, run:

```bash
python model/spam-tensor.py --evaluate --model_ckpt path/to/checkpoint.pth
```

### Experiment Notebook

You can also explore the `vector_mnist.ipynb` notebook in the `experiments/` directory for a step-by-step demonstration of the model on vectorized MNIST data.

---

## Method Summary

The TPAM framework uses a **rank-controlled tensor polynomial operator** to model high-dimensional data. Below is an illustration of the method:

![Method Illustration](image/README/1765540201894.png)

---

## Citation

If you use this repository in your research, please cite the original paper:

```bibtex
@article{2024Tensor,
  title={Tensor Polynomial Additive Model},
  author={ Chen, Yang  and  Zhu, Ce  and  Liu, Jiani  and  Liu, Yipeng },
  year={2024},
}

```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
