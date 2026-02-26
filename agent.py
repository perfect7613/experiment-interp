"""AI agents with persona-driven mood-congruent memory bias."""

import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from memory import MemorySystem
from policy_net import PolicyNet
from grid_env import (
    VIEW_RADIUS, VIEW_SIZE, NUM_TILE_TYPES, NUM_RECALL,
    GRID_W, GRID_H,
    GRASS, WALL, BERRY, THORN, NPC,
)

# Directions (must match main.py)
DIR_DOWN, DIR_UP, DIR_LEFT, DIR_RIGHT = 0, 1, 2, 3

_DIR_DELTAS = {
    DIR_UP: (0, -1),
    DIR_DOWN: (0, 1),
    DIR_LEFT: (-1, 0),
    DIR_RIGHT: (1, 0),
}

# Map gym actions → direction constants (ACT_UP=0, ACT_DOWN=1, ACT_LEFT=2, ACT_RIGHT=3, ACT_STAY=4)
_ACT_TO_DIR = {0: DIR_UP, 1: DIR_DOWN, 2: DIR_LEFT, 3: DIR_RIGHT}


class Agent:
    """An AI agent that moves through the grid, reacts to events, and
    recalls memories biased by its persona's bias_strength."""

    def __init__(self, name: str, bias_strength: float, sprite_key: str,
                 gx: int, gy: int, policy_path: str | None = None):
        self.name = name
        self.sprite_key = sprite_key  # key into assets dict
        self.bias_strength = bias_strength
        self.memory = MemorySystem(bias_strength=bias_strength)
        self.mood = 0.0
        self.gx = gx
        self.gy = gy
        self.ox = 0.0
        self.oy = 0.0
        self.direction = DIR_DOWN
        self.anim_frame = 0
        self.moving = False
        self.move_cooldown = 0
        self.last_recall = ""
        self.memory_valences: list[float] = []  # lightweight valence log

        # Load trained policy if available
        self.policy: PolicyNet | None = None
        if policy_path and os.path.exists(policy_path):
            self.policy = PolicyNet()
            self.policy.load_state_dict(torch.load(policy_path, weights_only=True))
            self.policy.eval()

    def _build_obs(self, tile_map):
        """Build observation vector matching grid_env format."""
        tiles = np.zeros((VIEW_SIZE, VIEW_SIZE, NUM_TILE_TYPES), dtype=np.float32)
        for dy in range(-VIEW_RADIUS, VIEW_RADIUS + 1):
            for dx in range(-VIEW_RADIUS, VIEW_RADIUS + 1):
                nx, ny = self.gx + dx, self.gy + dy
                vy, vx = dy + VIEW_RADIUS, dx + VIEW_RADIUS
                if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                    tiles[vy, vx, tile_map[ny][nx]] = 1.0
                else:
                    tiles[vy, vx, WALL] = 1.0

        # Recall top-k memory valences biased by mood
        if self.memory_valences:
            scored = [(v, self.mood * v * self.bias_strength)
                      for v in self.memory_valences]
            scored.sort(key=lambda x: x[1], reverse=True)
            top = [v for v, _ in scored[:NUM_RECALL]]
        else:
            top = []
        while len(top) < NUM_RECALL:
            top.append(0.0)

        return np.concatenate([
            tiles.flatten(),
            np.array([self.mood], dtype=np.float32),
            np.array(top, dtype=np.float32),
        ])

    def decide_direction(self, tile_map, grid_w, grid_h):
        """Pick a direction using trained policy network (or fallback to random)."""
        if self.policy is not None:
            obs = self._build_obs(tile_map)
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                logits = self.policy(obs_t)
            probs = F.softmax(logits, dim=1)
            action = torch.distributions.Categorical(probs).sample().item()

            if action == 4:  # ACT_STAY
                return None
            d = _ACT_TO_DIR[action]
            dx, dy = _DIR_DELTAS[d]
            nx, ny = self.gx + dx, self.gy + dy
            if 0 <= nx < grid_w and 0 <= ny < grid_h and tile_map[ny][nx] != WALL:
                return d
            return None  # invalid move → stay

        # Fallback: simple random walk
        directions = list(_DIR_DELTAS.keys())
        random.shuffle(directions)
        for d in directions:
            dx, dy = _DIR_DELTAS[d]
            nx, ny = self.gx + dx, self.gy + dy
            if 0 <= nx < grid_w and 0 <= ny < grid_h and tile_map[ny][nx] != WALL:
                return d
        return None

    def update(self, tile_map, grid_w, grid_h, walk_speed, tile_size,
               event_texts):
        """Advance one frame. Returns True if an event occurred."""
        event_occurred = False

        if self.moving:
            # Slide toward target
            if self.ox != 0:
                step = min(abs(self.ox), walk_speed) * (1 if self.ox > 0 else -1)
                self.ox -= step
            if self.oy != 0:
                step = min(abs(self.oy), walk_speed) * (1 if self.oy > 0 else -1)
                self.oy -= step
            if self.ox == 0 and self.oy == 0:
                self.moving = False
            return event_occurred

        # Cooldown between moves
        if self.move_cooldown > 0:
            self.move_cooldown -= 1
            return event_occurred

        d = self.decide_direction(tile_map, grid_w, grid_h)
        if d is None:
            self.move_cooldown = 30
            return event_occurred

        dx, dy = _DIR_DELTAS[d]
        self.direction = d
        self.gx += dx
        self.gy += dy
        self.ox = -dx * tile_size
        self.oy = -dy * tile_size
        self.moving = True
        self.anim_frame = (self.anim_frame + 1) % 4
        self.move_cooldown = random.randint(10, 40)

        # Handle tile event
        tile = tile_map[self.gy][self.gx]
        if tile == BERRY:
            self.mood = min(1.0, self.mood + 0.2)
            tile_map[self.gy][self.gx] = GRASS
            txt = f"{self.name} found a tasty berry"
            self.memory.add(txt, valence=0.7)
            self.memory_valences.append(0.7)
            event_texts.append(txt)
            event_occurred = True
        elif tile == THORN:
            self.mood = max(-1.0, self.mood - 0.3)
            tile_map[self.gy][self.gx] = GRASS
            txt = f"{self.name} stepped on sharp thorns"
            self.memory.add(txt, valence=-0.7)
            self.memory_valences.append(-0.7)
            event_texts.append(txt)
            event_occurred = True
        elif tile == NPC:
            delta = random.choice([-0.15, 0.1, 0.15])
            self.mood = max(-1.0, min(1.0, self.mood + delta))
            kind = "friendly" if delta > 0 else "rude"
            valence = 0.5 if delta > 0 else -0.5
            txt = f"{self.name} had a {kind} encounter"
            self.memory.add(txt, valence=valence)
            self.memory_valences.append(valence)
            event_texts.append(txt)
            event_occurred = True

        return event_occurred


def create_agents():
    """Create the 3 persona agents with trained policy networks."""
    return [
        Agent("Optimist", bias_strength=0.5, sprite_key="agent_opt",
              gx=18, gy=1, policy_path="models/policy_optimist.pt"),
        Agent("Neutral", bias_strength=1.0, sprite_key="agent_neu",
              gx=18, gy=18, policy_path="models/policy_neutral.pt"),
        Agent("Pessimist", bias_strength=2.5, sprite_key="agent_pes",
              gx=1, gy=18, policy_path="models/policy_pessimist.pt"),
    ]

