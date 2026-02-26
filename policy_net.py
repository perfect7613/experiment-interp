"""Policy network with named submodules for nnsight mechanistic interpretability.

Architecture (separate pathways for ablation/patching):
    tile_encoder   ─┐
    mood_encoder   ─┼─ fusion ─ action_head
    memory_encoder ─┘

Key circuit for mech interp:
    mood → mood_encoder → fusion → action_head
    mood → (external MemorySystem bias) → memory_encoder → fusion → action_head
"""

import torch
import torch.nn as nn

# Must match grid_env.py
VIEW_SIZE = 5
NUM_TILE_TYPES = 5
NUM_RECALL = 3
TILE_OBS_DIM = VIEW_SIZE * VIEW_SIZE * NUM_TILE_TYPES  # 125
NUM_ACTIONS = 5
OBS_DIM = TILE_OBS_DIM + 1 + NUM_RECALL  # 129


class PolicyNet(nn.Module):
    """Small policy network with separate named pathways for nnsight."""

    def __init__(self):
        super().__init__()
        self.tile_encoder = nn.Sequential(
            nn.Linear(TILE_OBS_DIM, 32),
            nn.ReLU(),
        )
        self.mood_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
        )
        self.memory_encoder = nn.Sequential(
            nn.Linear(NUM_RECALL, 16),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(32 + 16 + 16, 32),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(32, NUM_ACTIONS)

    def forward(self, obs):
        """obs shape: (batch, 129) = tiles(125) + mood(1) + memories(3)."""
        tiles = obs[:, :TILE_OBS_DIM]
        mood = obs[:, TILE_OBS_DIM:TILE_OBS_DIM + 1]
        memories = obs[:, TILE_OBS_DIM + 1:]

        tile_feat = self.tile_encoder(tiles)      # (batch, 32)
        mood_feat = self.mood_encoder(mood)        # (batch, 16)
        mem_feat = self.memory_encoder(memories)   # (batch, 16)

        combined = torch.cat([tile_feat, mood_feat, mem_feat], dim=1)
        fused = self.fusion(combined)              # (batch, 32)
        logits = self.action_head(fused)           # (batch, 5)
        return logits

