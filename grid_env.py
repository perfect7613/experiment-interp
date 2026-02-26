"""Gymnasium environment wrapping the grid world for RL training."""

import gymnasium as gym
import numpy as np
import random
from gymnasium import spaces

# Tile types (match main.py)
GRASS, WALL, BERRY, THORN, NPC = 0, 1, 2, 3, 4
NUM_TILE_TYPES = 5

# Actions
ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_STAY = 0, 1, 2, 3, 4
_ACT_DELTAS = {
    ACT_UP: (0, -1),
    ACT_DOWN: (0, 1),
    ACT_LEFT: (-1, 0),
    ACT_RIGHT: (1, 0),
    ACT_STAY: (0, 0),
}

GRID_W, GRID_H = 20, 20
VIEW_RADIUS = 2
VIEW_SIZE = 2 * VIEW_RADIUS + 1  # 5
NUM_RECALL = 3

# obs = 5x5x5 one-hot tiles (125) + mood (1) + memory valences (3) = 129
OBS_DIM = VIEW_SIZE * VIEW_SIZE * NUM_TILE_TYPES + 1 + NUM_RECALL

# fmt: off
_BASE_MAP = [
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    [1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1],
    [1,0,2,0,0,0,0,0,0,1,0,0,3,0,0,0,0,2,0,1],
    [1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,1],
    [1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,1],
    [1,0,3,0,0,1,1,1,0,0,0,1,1,1,0,0,0,4,0,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,1],
    [1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,0,0,2,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,1],
    [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
    [1,0,0,0,0,1,1,1,0,0,0,1,1,1,0,0,0,0,0,1],
    [1,0,4,0,0,1,0,0,0,0,0,0,0,1,0,0,3,0,0,1],
    [1,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,1],
    [1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1],
    [1,0,2,0,0,0,0,3,0,1,0,0,0,0,0,2,0,4,0,1],
    [1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1],
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
]
# fmt: on


class GridEnv(gym.Env):
    """Grid world with mood and memory for RL training."""

    metadata = {"render_modes": []}

    def __init__(self, bias_strength=1.0, max_steps=200):
        super().__init__()
        self.bias_strength = bias_strength
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )

        self.tile_map = None
        self.gx = self.gy = 0
        self.mood = 0.0
        self.memory_valences: list[float] = []
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.tile_map = [row[:] for row in _BASE_MAP]
        # Random start position on grass
        while True:
            self.gx = self.np_random.integers(1, GRID_W - 1)
            self.gy = self.np_random.integers(1, GRID_H - 1)
            if self.tile_map[self.gy][self.gx] == GRASS:
                break
        self.mood = 0.0
        self.memory_valences = []
        self.steps = 0
        return self._obs(), {}

    def _recall_valences(self):
        """Return top-k memory valences biased by current mood."""
        if not self.memory_valences:
            return [0.0] * NUM_RECALL
        scored = [(v, self.mood * v * self.bias_strength) for v in self.memory_valences]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = [v for v, _ in scored[:NUM_RECALL]]
        while len(top) < NUM_RECALL:
            top.append(0.0)
        return top

    def _obs(self):
        """Build flat observation vector."""
        tiles = np.zeros((VIEW_SIZE, VIEW_SIZE, NUM_TILE_TYPES), dtype=np.float32)
        for dy in range(-VIEW_RADIUS, VIEW_RADIUS + 1):
            for dx in range(-VIEW_RADIUS, VIEW_RADIUS + 1):
                nx, ny = self.gx + dx, self.gy + dy
                vy, vx = dy + VIEW_RADIUS, dx + VIEW_RADIUS
                if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                    tiles[vy, vx, self.tile_map[ny][nx]] = 1.0
                else:
                    tiles[vy, vx, WALL] = 1.0
        return np.concatenate([
            tiles.flatten(),
            np.array([self.mood], dtype=np.float32),
            np.array(self._recall_valences(), dtype=np.float32),
        ])

    def step(self, action):
        self.steps += 1
        reward = -0.01

        dx, dy = _ACT_DELTAS[action]
        nx, ny = self.gx + dx, self.gy + dy
        if 0 <= nx < GRID_W and 0 <= ny < GRID_H and self.tile_map[ny][nx] != WALL:
            self.gx, self.gy = nx, ny

        tile = self.tile_map[self.gy][self.gx]
        if tile == BERRY:
            self.mood = min(1.0, self.mood + 0.2)
            self.tile_map[self.gy][self.gx] = GRASS
            self.memory_valences.append(0.7)
            reward += 1.0
        elif tile == THORN:
            self.mood = max(-1.0, self.mood - 0.3)
            self.tile_map[self.gy][self.gx] = GRASS
            self.memory_valences.append(-0.7)
            reward -= 1.0
        elif tile == NPC:
            delta = random.choice([-0.15, 0.1, 0.15])
            self.mood = max(-1.0, min(1.0, self.mood + delta))
            self.memory_valences.append(0.5 if delta > 0 else -0.5)
            reward += 0.3 if delta > 0 else -0.3

        # Mood decay
        if abs(self.mood) > 0.005:
            self.mood -= 0.002 * (1 if self.mood > 0 else -1)
            if abs(self.mood) < 0.005:
                self.mood = 0.0

        # Respawn items
        if random.random() < 0.01:
            r = random.randint(1, GRID_H - 2)
            c = random.randint(1, GRID_W - 2)
            if self.tile_map[r][c] == GRASS:
                self.tile_map[r][c] = random.choice([BERRY, THORN])

        truncated = self.steps >= self.max_steps
        return self._obs(), reward, False, truncated, {"mood": self.mood}

