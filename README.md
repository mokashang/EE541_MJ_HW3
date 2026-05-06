# Linear Models: MMSE, PCA, and Polynomial Regression

Three short modules covering the core estimation and dimensionality-reduction
machinery underneath linear ML models — written as a self-contained reference
with worked-out derivations and reproducible code.

## Modules

### `mmse_estimation/` — Linear Minimum Mean-Square-Error Estimation

LaTeX writeup deriving the linear MMSE estimator $\hat{Y} = w^\top X$ for
zero-mean variables, the resulting MMSE in terms of the joint covariance,
and the Gaussian case where the linear estimator coincides with the
conditional expectation $\mathbb{E}[Y \mid X]$.

### `pca_eigenanalysis/` — Eigenanalysis of a Covariance Matrix

Eigendecomposition of a 3×3 covariance matrix from first principles:
characteristic polynomial, eigenvectors, spectral decomposition
$\mathbf{K} = \sum_k \lambda_k \mathbf{e}_k \mathbf{e}_k^\top$, the
Karhunen–Loève expansion, and the closed-form reconstruction error of a
two-component PCA approximation (it equals the discarded eigenvalue).

### `polynomial_regression/` — Polynomial Ridge Regression

NumPy implementation of polynomial regression on a synthetic 1-D signal:

- Plain least squares for $d \in \{3, 5, 7, 9\}$ — diagnoses ill
  conditioning of $\mathbf{X}^\top \mathbf{X}$ as degree grows.
- $\ell_2$-regularized fit at $d = 5$ over a sweep of $\alpha$ — recovers
  numerical stability and improves test MSE.
- Bias-variance commentary backed by train/test MSE-vs-degree and
  MSE-vs-$\alpha$ curves.

Output artifacts (committed alongside the notebook):

- `coeff.txt` — best regularized coefficient vector
- `poly_fits.png`, `mse_vs_degree.png`, `mse_vs_alpha.png` — figures

## Running

```bash
pip install -r polynomial_regression/requirements.txt
jupyter notebook polynomial_regression/polynomial_regression.ipynb
```

The two LaTeX modules can be compiled with any `pdflatex`:

```bash
pdflatex mmse_estimation/mmse_estimation.tex
pdflatex pca_eigenanalysis/pca_eigenanalysis.tex
```
