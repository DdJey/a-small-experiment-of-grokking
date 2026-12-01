# a-little-experiment

# Grokking in Modular Arithmetic

A small-scale empirical study reproducing the *grokking* phenomenon (delayed generalization after overfitting) in a single-layer Transformer trained on modular addition $(a + b) \bmod 97$.

Beyond tracking train/test accuracy, this script probes how internal representations evolve across the memorization-to-generalization phase transition from three complementary angles:

- **Representation Geometry:** intra-class spherical variance (Neural Collapse) and inter-class hyperspherical uniformity (log Gaussian potential).
- **Matrix Entropy:** Vendi effective rank ($VS_1$) of normalized final-layer representations to track dimensional compression.
- **Mechanistic Circuit:** discrete Fourier transform (DFT) spectrum of the learned token embedding matrix $W_E$.

## Results

![Grokking dynamics and representation probes](grokking_dynamics.png)

With strong weight decay ($\lambda = 1.0$) and 30% training data, the model rapidly memorizes the training split while test accuracy stays near zero, then undergoes a sharp generalization transition around 3,000–4,500 steps—coinciding with intra-class collapse, a drop in Vendi effective rank, and the emergence of sparse dominant Fourier frequencies in $W_E$.

## Usage

```bash
pip install torch numpy matplotlib
python grokking_probe.py

with the help of ai to establish the experiment.
easy to run on your own pc.
