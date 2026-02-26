"""Mechanistic interpretability experiments on the policy network.

Uses nnsight to:
1. Log activations from all named submodules
2. Ablation: zero out mood_encoder / memory_encoder to measure causal contribution
3. Activation patching: swap mood positive↔negative, measure action shift
"""

import torch
import torch.nn.functional as F
import numpy as np
from nnsight import NNsight

from policy_net import PolicyNet, TILE_OBS_DIM, NUM_RECALL, OBS_DIM
from grid_env import GridEnv


def load_policy(name: str) -> NNsight:
    """Load a trained policy and wrap with nnsight."""
    policy = PolicyNet()
    policy.load_state_dict(torch.load(f"models/policy_{name}.pt", weights_only=True))
    policy.eval()
    return NNsight(policy)


def make_obs_batch(n=200, bias_strength=1.0, seed=42):
    """Generate diverse observations by running random actions in the env."""
    env = GridEnv(bias_strength=bias_strength)
    rng = np.random.default_rng(seed)
    observations = []
    moods = []

    for _ in range(n):
        obs, _ = env.reset(seed=int(rng.integers(0, 100000)))
        # Take some random steps to build memory and vary mood
        for _ in range(rng.integers(5, 50)):
            obs, _, _, truncated, info = env.step(env.action_space.sample())
            if truncated:
                break
        observations.append(obs)
        moods.append(info["mood"])

    return torch.FloatTensor(np.array(observations)), np.array(moods)


# ── Experiment 1: Activation Logging ──────────────────────────────────────

def log_activations(model: NNsight, obs_batch: torch.Tensor):
    """Log activations from all submodules for a batch of observations."""
    with model.trace(obs_batch):
        tile_act = model.tile_encoder.output.save()
        mood_act = model.mood_encoder.output.save()
        mem_act = model.memory_encoder.output.save()
        fusion_act = model.fusion.output.save()
        logits = model.action_head.output.save()

    return {
        "tile_encoder": tile_act.detach(),
        "mood_encoder": mood_act.detach(),
        "memory_encoder": mem_act.detach(),
        "fusion": fusion_act.detach(),
        "logits": logits.detach(),
    }


# ── Experiment 2: Ablation ────────────────────────────────────────────────

def ablation_experiment(model: NNsight, obs_batch: torch.Tensor):
    """Zero-ablate mood_encoder and memory_encoder, measure KL divergence."""
    # Baseline
    with model.trace(obs_batch):
        baseline_logits = model.action_head.output.save()
    baseline_probs = F.softmax(baseline_logits.detach(), dim=1)

    # Ablate mood_encoder
    with model.trace(obs_batch):
        model.mood_encoder.output[:] = 0
        mood_ablated_logits = model.action_head.output.save()
    mood_ablated_probs = F.softmax(mood_ablated_logits.detach(), dim=1)

    # Ablate memory_encoder
    with model.trace(obs_batch):
        model.memory_encoder.output[:] = 0
        mem_ablated_logits = model.action_head.output.save()
    mem_ablated_probs = F.softmax(mem_ablated_logits.detach(), dim=1)

    # Ablate both
    with model.trace(obs_batch):
        model.mood_encoder.output[:] = 0
        model.memory_encoder.output[:] = 0
        both_ablated_logits = model.action_head.output.save()
    both_ablated_probs = F.softmax(both_ablated_logits.detach(), dim=1)

    def kl_div(p, q):
        return F.kl_div(q.log(), p, reduction="batchmean").item()

    return {
        "mood_ablation_kl": kl_div(baseline_probs, mood_ablated_probs),
        "memory_ablation_kl": kl_div(baseline_probs, mem_ablated_probs),
        "both_ablation_kl": kl_div(baseline_probs, both_ablated_probs),
    }


# ── Experiment 3: Activation Patching ─────────────────────────────────────

def patching_experiment(model: NNsight, obs_batch: torch.Tensor):
    """Patch mood from current value to opposite sign, measure action shift."""
    n = obs_batch.shape[0]

    # Create patched observations: flip mood sign
    patched_obs = obs_batch.clone()
    patched_obs[:, TILE_OBS_DIM] = -patched_obs[:, TILE_OBS_DIM]

    # Also flip memory valences (simulate what biased recall would produce)
    patched_obs[:, TILE_OBS_DIM + 1:] = -patched_obs[:, TILE_OBS_DIM + 1:]

    # Clean run — save in execution order (mood_encoder before action_head)
    with model.trace(obs_batch):
        clean_mood_act = model.mood_encoder.output.clone().save()
        clean_logits = model.action_head.output.save()
    clean_probs = F.softmax(clean_logits.detach(), dim=1)

    # Patched run: use patched obs but replace mood_encoder activations
    # with those from the clean run (isolates mood_encoder's causal role)
    with model.trace(patched_obs):
        model.mood_encoder.output[:] = clean_mood_act
        patched_logits = model.action_head.output.save()
    patched_probs = F.softmax(patched_logits.detach(), dim=1)

    # Full patched run (no intervention — both mood and memory changed)
    with model.trace(patched_obs):
        full_patched_logits = model.action_head.output.save()
    full_patched_probs = F.softmax(full_patched_logits.detach(), dim=1)

    def kl_div(p, q):
        return F.kl_div(q.log(), p, reduction="batchmean").item()

    return {
        "full_patch_kl": kl_div(clean_probs, full_patched_probs),
        "mood_restored_kl": kl_div(clean_probs, patched_probs),
        "memory_only_effect": kl_div(clean_probs, full_patched_probs)
                            - kl_div(clean_probs, patched_probs),
    }


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    personas = [
        ("optimist",  0.5),
        ("neutral",   1.0),
        ("pessimist", 2.5),
    ]

    for name, bias in personas:
        print(f"\n{'='*60}")
        print(f"  {name.upper()} (bias_strength={bias})")
        print(f"{'='*60}")

        model = load_policy(name)
        obs_batch, moods = make_obs_batch(n=200, bias_strength=bias)

        # 1. Activation logging
        acts = log_activations(model, obs_batch)
        print(f"\n[Activations]")
        for k, v in acts.items():
            print(f"  {k:20s}  shape={str(list(v.shape)):16s}  "
                  f"mean={v.mean():.4f}  std={v.std():.4f}")

        # 2. Ablation
        abl = ablation_experiment(model, obs_batch)
        print(f"\n[Ablation KL divergence from baseline]")
        print(f"  mood_encoder zeroed:   {abl['mood_ablation_kl']:.6f}")
        print(f"  memory_encoder zeroed: {abl['memory_ablation_kl']:.6f}")
        print(f"  both zeroed:           {abl['both_ablation_kl']:.6f}")

        # 3. Patching
        pat = patching_experiment(model, obs_batch)
        print(f"\n[Activation Patching]")
        print(f"  Full mood+memory flip KL:      {pat['full_patch_kl']:.6f}")
        print(f"  Mood restored (memory only):   {pat['mood_restored_kl']:.6f}")
        print(f"  Memory-only causal effect:     {pat['memory_only_effect']:.6f}")

        # Mood correlation with action distribution
        logits = acts["logits"]
        probs = F.softmax(logits, dim=1).numpy()
        moods_arr = moods
        neg_mask = moods_arr < -0.1
        pos_mask = moods_arr > 0.1
        if neg_mask.sum() > 5 and pos_mask.sum() > 5:
            neg_probs = probs[neg_mask].mean(axis=0)
            pos_probs = probs[pos_mask].mean(axis=0)
            print(f"\n[Action probs by mood]")
            actions = ["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
            print(f"  {'':8s}  " + "  ".join(f"{a:>6s}" for a in actions))
            print(f"  {'neg mood':8s}  " + "  ".join(f"{p:6.3f}" for p in neg_probs))
            print(f"  {'pos mood':8s}  " + "  ".join(f"{p:6.3f}" for p in pos_probs))
        else:
            print(f"\n[Action probs by mood]  Not enough mood variance "
                  f"(neg={neg_mask.sum()}, pos={pos_mask.sum()})")

    print(f"\n{'='*60}")
    print("Done. Key finding: compare ablation KL values across personas.")
    print("Higher KL = that pathway has more causal influence on decisions.")
    print("Pessimist should show larger memory_encoder KL due to bias=2.5.")

