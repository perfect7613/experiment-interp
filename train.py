"""Train policy networks using REINFORCE for each persona."""

import os
import torch
import torch.nn.functional as F
import numpy as np
from grid_env import GridEnv
from policy_net import PolicyNet


def train(bias_strength=1.0, episodes=500, lr=3e-3, gamma=0.99):
    """Train a single policy network with given bias_strength."""
    env = GridEnv(bias_strength=bias_strength)
    policy = PolicyNet()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    reward_history = []

    for ep in range(episodes):
        obs, _ = env.reset()
        log_probs = []
        rewards = []

        done = False
        while not done:
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            logits = policy(obs_t)
            probs = F.softmax(logits, dim=1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))

            obs, reward, terminated, truncated, info = env.step(action.item())
            rewards.append(reward)
            done = terminated or truncated

        # Compute discounted returns
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.FloatTensor(returns)
        if returns.std() > 1e-8:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Policy gradient loss
        loss = torch.tensor(0.0)
        for lp, G in zip(log_probs, returns):
            loss = loss - lp * G

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        ep_reward = sum(rewards)
        reward_history.append(ep_reward)

        if (ep + 1) % 50 == 0:
            avg = np.mean(reward_history[-50:])
            print(f"  ep {ep+1}/{episodes}  avg_reward={avg:.2f}  "
                  f"last_mood={info['mood']:.2f}")

    return policy, reward_history


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    personas = [
        ("optimist",  0.5),
        ("neutral",   1.0),
        ("pessimist", 2.5),
    ]

    for name, bias in personas:
        print(f"\n{'='*50}")
        print(f"Training {name} (bias_strength={bias})")
        print(f"{'='*50}")
        policy, history = train(bias_strength=bias, episodes=500)
        path = f"models/policy_{name}.pt"
        torch.save(policy.state_dict(), path)
        print(f"Saved {path}  final_avg={np.mean(history[-50:]):.2f}")

