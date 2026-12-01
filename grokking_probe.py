import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# Experiment config: modular addition (a + b) mod p
P = 97
TRAIN_FRAC = 0.3
D_MODEL = 128
N_HEADS = 4
EPOCHS = 15000
LR = 1e-3
WEIGHT_DECAY = 1.0  # strong weight decay drives delayed generalization
PROBE_EVERY = 100
SEED = 42
PLOT_PATH = "grokking_dynamics.png"


def make_dataset(p: int, train_frac: float, device: torch.device):
    """Build full (a, b, '=') -> (a + b) mod p dataset and random train/test split."""
    a_grid, b_grid = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a_flat = a_grid.reshape(-1)
    b_flat = b_grid.reshape(-1)
    eq_token = torch.full_like(a_flat, p)  # token id p represents '='

    x_all = torch.stack([a_flat, b_flat, eq_token], dim=1).to(device)
    y_all = ((a_flat + b_flat) % p).to(device)

    perm = torch.randperm(p * p, device=device)
    n_train = int(p * p * train_frac)
    train_idx, test_idx = perm[:n_train], perm[n_train:]
    return x_all, y_all, train_idx, test_idx


class ModularTransformer(nn.Module):
    """Single-layer Transformer for modular arithmetic with hidden-state access."""

    def __init__(self, p: int, d_model: int, n_heads: int):
        super().__init__()
        self.token_emb = nn.Embedding(p + 1, d_model)
        self.pos_emb = nn.Embedding(3, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(pos)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.ln1(h + attn_out)
        h = self.ln2(h + self.mlp(h))
        h_final = h[:, -1, :]  # representation at the '=' position
        logits = self.unembed(h_final)
        if return_hidden:
            return logits, h_final
        return logits


@torch.no_grad()
def run_probes(model: ModularTransformer, x_all, y_all, train_idx, test_idx, p: int):
    model.eval()
    logits_all, h_all = model(x_all, return_hidden=True)

    train_loss = F.cross_entropy(logits_all[train_idx], y_all[train_idx]).item()
    test_loss = F.cross_entropy(logits_all[test_idx], y_all[test_idx]).item()
    train_acc = (logits_all[train_idx].argmax(dim=-1) == y_all[train_idx]).float().mean().item()
    test_acc = (logits_all[test_idx].argmax(dim=-1) == y_all[test_idx]).float().mean().item()

    # Project final representations onto the unit hypersphere
    z_all = F.normalize(h_all.float(), p=2, dim=-1)

    # Class means and intra-class spherical variance (NC1 proxy)
    class_means = []
    intra_vars = []
    for c in range(p):
        z_c = z_all[y_all == c]
        mu_c = F.normalize(z_c.mean(dim=0, keepdim=True), p=2, dim=-1)
        class_means.append(mu_c)
        intra_vars.append(((z_c - mu_c) ** 2).sum(dim=-1).mean().item())

    means = torch.cat(class_means, dim=0)  # [p, d_model]
    intra_var = float(np.mean(intra_vars))

    # Inter-class hyperspherical uniformity (Gaussian potential, t = 2.0)
    sq_dist = 2.0 - 2.0 * (means @ means.T)
    off_diag = ~torch.eye(p, dtype=torch.bool, device=x_all.device)
    uniformity = torch.log(torch.exp(-2.0 * sq_dist[off_diag]).mean()).item()

    # Effective rank via Vendi score of the normalized cosine Gram matrix.
    # Z^T Z / N shares the same non-zero eigenvalues as Z Z^T / N, while being d x d instead of N x N.
    cov = (z_all.T @ z_all) / len(z_all)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
    eigvals = eigvals / eigvals.sum()
    vendi_rank = torch.exp(-(eigvals * torch.log(eigvals)).sum()).item()

    return train_loss, test_loss, train_acc, test_acc, intra_var, uniformity, vendi_rank


def plot_results(history: dict, freq_energy: np.ndarray, p: int, save_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    steps = history["step"]

    # (A) Memorization vs. delayed generalization
    axes[0, 0].plot(steps, history["tr_acc"], label="Train accuracy", color="#1f77b4", lw=2)
    axes[0, 0].plot(steps, history["te_acc"], label="Test accuracy", color="#d62728", lw=2.2)
    axes[0, 0].set_title("(A) Grokking Phase Transition", fontweight="bold")
    axes[0, 0].set_xlabel("Optimization Steps")
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # (B) Intra-class collapse and inter-class hyperspherical uniformity
    ax2 = axes[0, 1]
    ax2.plot(steps, history["intra_var"], color="#2ca02c", lw=2)
    ax2.set_ylabel("Intra-Class Spherical Variance", color="#2ca02c")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(steps, history["uniformity"], color="#9467bd", lw=1.8, ls="--")
    ax2_twin.set_ylabel("Inter-Class Log Potential", color="#9467bd")
    ax2.set_title("(B) Representation Geometry: Collapse & Uniformity", fontweight="bold")
    ax2.set_xlabel("Optimization Steps")
    ax2.grid(alpha=0.3)

    # (C) Vendi effective rank
    axes[1, 0].plot(steps, history["vendi"], color="#ff7f0e", lw=2)
    axes[1, 0].set_title("(C) Matrix Entropy (Vendi Effective Rank)", fontweight="bold")
    axes[1, 0].set_xlabel("Optimization Steps")
    axes[1, 0].set_ylabel("Effective Rank ($VS_1$)")
    axes[1, 0].grid(alpha=0.3)

    # (D) Discrete Fourier spectrum of token embeddings W_E
    freqs = np.arange(1, len(freq_energy))
    axes[1, 1].bar(freqs, freq_energy[1:], color="#17becf", edgecolor="black", alpha=0.85)
    axes[1, 1].set_title("(D) Fourier Spectrum of Token Embeddings ($W_E$)", fontweight="bold")
    axes[1, 1].set_xlabel(f"Frequency $k$ ($\omega_k = 2\pi k / {p}$)")
    axes[1, 1].set_ylabel("Mean Spectral Energy")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_all, y_all, train_idx, test_idx = make_dataset(P, TRAIN_FRAC, device)
    x_train, y_train = x_all[train_idx], y_all[train_idx]

    model = ModularTransformer(P, D_MODEL, N_HEADS).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.98)
    )

    history = {
        k: [] for k in ["step", "tr_loss", "te_loss", "tr_acc", "te_acc", "intra_var", "uniformity", "vendi"]
    }

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running on {device} ({dev_name})")
    t0 = time.time()

    for step in range(EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x_train), y_train)
        loss.backward()
        optimizer.step()

        if step % PROBE_EVERY == 0:
            metrics = run_probes(model, x_all, y_all, train_idx, test_idx, P)
            for k, v in zip(history.keys(), (step, *metrics)):
                history[k].append(v)

            if step % 1500 == 0:
                _, _, tr_a, te_a, intra_var, _, vendi = metrics
                print(
                    f"step {step:5d} | train_acc {tr_a*100:5.1f}% | test_acc {te_a*100:5.1f}% | "
                    f"intra_var {intra_var:.4f} | vendi {vendi:5.1f}"
                )

    print(f"Done in {time.time() - t0:.1f}s.")

    # Compute DFT energy across embedding dimensions for digits 0..P-1
    with torch.no_grad():
        w_e = model.token_emb.weight[:P, :].detach().cpu().numpy()
        spectrum = np.abs(np.fft.rfft(w_e, axis=0))
        freq_energy = (spectrum ** 2).mean(axis=1)

    plot_results(history, freq_energy, P, PLOT_PATH)
    print(f"Saved figure to {PLOT_PATH}")


if __name__ == "__main__":
    main()
