"""Visualization of mechanistic interpretability experiment results."""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from experiment import (
    load_policy, make_obs_batch, log_activations,
    ablation_experiment, patching_experiment,
)
from policy_net import TILE_OBS_DIM

os.makedirs("plots", exist_ok=True)

PERSONAS = [("optimist", 0.5), ("neutral", 1.0), ("pessimist", 2.5)]


def plot_ablation_comparison():
    """Bar chart: KL divergence from ablating each pathway, per persona."""
    mood_kls, mem_kls, both_kls = [], [], []

    for name, bias in PERSONAS:
        model = load_policy(name)
        obs, _ = make_obs_batch(n=200, bias_strength=bias)
        abl = ablation_experiment(model, obs)
        mood_kls.append(abl["mood_ablation_kl"])
        mem_kls.append(abl["memory_ablation_kl"])
        both_kls.append(abl["both_ablation_kl"])

    x = np.arange(3)
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, mood_kls, w, label="Mood encoder ablated", color="#4C72B0")
    ax.bar(x, mem_kls, w, label="Memory encoder ablated", color="#DD8452")
    ax.bar(x + w, both_kls, w, label="Both ablated", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(bias={b})" for n, b in PERSONAS])
    ax.set_ylabel("KL Divergence from Baseline")
    ax.set_title("Causal Importance of Mood & Memory Pathways")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/ablation_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved plots/ablation_comparison.png")


def plot_activation_heatmaps():
    """Heatmap of fusion layer activations, sorted by mood."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, (name, bias) in enumerate(PERSONAS):
        model = load_policy(name)
        obs, moods = make_obs_batch(n=200, bias_strength=bias)
        acts = log_activations(model, obs)

        # Sort by mood
        order = np.argsort(moods)
        fusion_sorted = acts["fusion"][order].numpy()
        mood_sorted = moods[order]

        ax = axes[idx]
        sns.heatmap(fusion_sorted, ax=ax, cmap="RdBu_r", center=0,
                    xticklabels=False, yticklabels=False, cbar_kws={"shrink": 0.6})
        ax.set_title(f"{name.capitalize()}\n(bias={bias})")
        ax.set_xlabel("Fusion neuron")
        ax.set_ylabel("Observations (sorted by mood ↑)")

        # Add mood color bar on left
        for i, m in enumerate(mood_sorted):
            color = (1, 0, 0) if m < 0 else (0, 0.7, 0) if m > 0 else (0.5, 0.5, 0.5)
            ax.plot(-0.5, i, 's', color=color, markersize=1, clip_on=False)

    fig.suptitle("Fusion Layer Activations (sorted by mood)", fontsize=14)
    fig.tight_layout()
    fig.savefig("plots/fusion_heatmaps.png", dpi=150)
    plt.close(fig)
    print("Saved plots/fusion_heatmaps.png")


def plot_mood_action_sweep():
    """Sweep mood from -1 to +1 with fixed tiles, show action probabilities."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, (name, bias) in enumerate(PERSONAS):
        model = load_policy(name)
        # Use one baseline observation, vary mood
        obs_base, _ = make_obs_batch(n=1, bias_strength=bias, seed=0)
        obs_base = obs_base[0]

        moods_sweep = np.linspace(-1, 1, 50)
        all_probs = []
        for m in moods_sweep:
            obs_mod = obs_base.clone()
            obs_mod[TILE_OBS_DIM] = m
            # Also set memory valences proportional to mood (simulates biased recall)
            obs_mod[TILE_OBS_DIM + 1:] = m * 0.7
            with torch.no_grad():
                logits = model._model(obs_mod.unsqueeze(0))
            probs = F.softmax(logits, dim=1).squeeze().numpy()
            all_probs.append(probs)

        all_probs = np.array(all_probs)
        ax = axes[idx]
        actions = ["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
        colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
        for a_idx, (a_name, color) in enumerate(zip(actions, colors)):
            ax.plot(moods_sweep, all_probs[:, a_idx], label=a_name, color=color)
        ax.set_xlabel("Mood")
        ax.set_ylabel("Action Probability")
        ax.set_title(f"{name.capitalize()} (bias={bias})")
        ax.legend(fontsize=8)
        ax.set_xlim(-1, 1)
        ax.set_ylim(0, 1)

    fig.suptitle("Action Probabilities vs Mood", fontsize=14)
    fig.tight_layout()
    fig.savefig("plots/mood_action_sweep.png", dpi=150)
    plt.close(fig)
    print("Saved plots/mood_action_sweep.png")


def plot_patching_comparison():
    """Bar chart: patching experiment results across personas."""
    full_kls, mood_rest_kls, mem_effs = [], [], []

    for name, bias in PERSONAS:
        model = load_policy(name)
        obs, _ = make_obs_batch(n=200, bias_strength=bias)
        pat = patching_experiment(model, obs)
        full_kls.append(pat["full_patch_kl"])
        mood_rest_kls.append(pat["mood_restored_kl"])
        mem_effs.append(abs(pat["memory_only_effect"]))

    x = np.arange(3)
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, full_kls, w, label="Full flip (mood+memory)", color="#4C72B0")
    ax.bar(x, mood_rest_kls, w, label="Mood restored (memory-only)", color="#DD8452")
    ax.bar(x + w, mem_effs, w, label="|Memory-only effect|", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(bias={b})" for n, b in PERSONAS])
    ax.set_ylabel("KL Divergence")
    ax.set_title("Activation Patching: Mood vs Memory Causal Effects")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/patching_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved plots/patching_comparison.png")


if __name__ == "__main__":
    print("Generating visualizations...")
    plot_ablation_comparison()
    plot_activation_heatmaps()
    plot_mood_action_sweep()
    plot_patching_comparison()
    print("\nAll plots saved to plots/ directory.")

