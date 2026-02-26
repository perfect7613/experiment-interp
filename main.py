"""MechInterp: Grid World with affective memory system."""

import pygame
import random
import sys
import os

from memory import MemorySystem
from agent import create_agents

# --- Constants ---
TILE_PX = 16                    # Source sprite size
SCALE = 3                       # 3x scale → 48px display tiles
TILE_SIZE = TILE_PX * SCALE     # 48
GRID_W, GRID_H = 20, 20
MOOD_BAR_H = 30
SCREEN_W = GRID_W * TILE_SIZE   # 960
SCREEN_H = GRID_H * TILE_SIZE + MOOD_BAR_H  # 990
FPS = 60
WALK_SPEED = 4                  # pixels per frame during movement

ASSET_DIR = os.path.join("assets", "Ninja Adventure - Asset Pack")

# Tile types
GRASS, WALL, BERRY, THORN, NPC = 0, 1, 2, 3, 4

# Character directions (row order in Walk.png: down, up, left, right)
DIR_DOWN, DIR_UP, DIR_LEFT, DIR_RIGHT = 0, 1, 2, 3

# --- Map (20x20) ---
# fmt: off
TILE_MAP = [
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


# --- Asset loading helpers ---

def _tile(surface, col, row):
    """Crop one 16x16 tile from a tileset and scale to TILE_SIZE."""
    sub = surface.subsurface(pygame.Rect(col * TILE_PX, row * TILE_PX, TILE_PX, TILE_PX))
    return pygame.transform.scale(sub, (TILE_SIZE, TILE_SIZE))


def _load_walk(path):
    """Load 64x64 Walk.png → {direction: [4 scaled frames]}."""
    sheet = pygame.image.load(path).convert_alpha()
    frames = {}
    for d in range(4):
        frames[d] = []
        for f in range(4):
            sub = sheet.subsurface(pygame.Rect(f * TILE_PX, d * TILE_PX, TILE_PX, TILE_PX))
            frames[d].append(pygame.transform.scale(sub, (TILE_SIZE, TILE_SIZE)))
    return frames


def _load_item(path):
    """Load a single item image and scale to TILE_SIZE."""
    img = pygame.image.load(path).convert_alpha()
    return pygame.transform.scale(img, (TILE_SIZE, TILE_SIZE))


def _asset(*parts):
    """Build path under ASSET_DIR."""
    return os.path.join(ASSET_DIR, *parts)


def load_assets():
    """Load all tile sprites, items, and character animations."""
    field = pygame.image.load(_asset("Backgrounds", "Tilesets", "TilesetField.png")).convert_alpha()
    nature = pygame.image.load(_asset("Backgrounds", "Tilesets", "TilesetNature.png")).convert_alpha()

    grass = _tile(field, 0, 0)
    wall = _tile(nature, 5, 2)  # dense tree/bush tile

    berry = _load_item(_asset("Items", "Food", "Onigiri.png"))
    thorn = _load_item(_asset("Items", "Projectile", "Caltrop.png"))

    npc_frames = _load_walk(_asset("Actor", "Characters", "Monk", "SeparateAnim", "Walk.png"))
    npc_sprite = npc_frames[DIR_DOWN][0]

    player_frames = _load_walk(_asset("Actor", "Characters", "Boy", "SeparateAnim", "Walk.png"))

    # Agent character sprites
    agent_opt = _load_walk(_asset("Actor", "Characters", "Princess", "SeparateAnim", "Walk.png"))
    agent_neu = _load_walk(_asset("Actor", "Characters", "Villager", "SeparateAnim", "Walk.png"))
    agent_pes = _load_walk(_asset("Actor", "Characters", "Skeleton", "SeparateAnim", "Walk.png"))

    return {
        "grass": grass,
        "wall": wall,
        "berry": berry,
        "thorn": thorn,
        "npc": npc_sprite,
        "player": player_frames,
        "agent_opt": agent_opt,
        "agent_neu": agent_neu,
        "agent_pes": agent_pes,
    }


# --- Drawing ---

def draw_grid(screen, tile_map, assets):
    """Draw tile map using sprites. Items/NPCs are drawn on top of grass."""
    grass = assets["grass"]
    wall = assets["wall"]
    berry = assets["berry"]
    thorn = assets["thorn"]
    npc = assets["npc"]

    for r in range(GRID_H):
        for c in range(GRID_W):
            x, y = c * TILE_SIZE, r * TILE_SIZE
            tile = tile_map[r][c]
            if tile == WALL:
                screen.blit(wall, (x, y))
            else:
                screen.blit(grass, (x, y))
                if tile == BERRY:
                    screen.blit(berry, (x, y))
                elif tile == THORN:
                    screen.blit(thorn, (x, y))
                elif tile == NPC:
                    screen.blit(npc, (x, y))


def draw_player(screen, gx, gy, ox, oy, assets, direction, anim_frame):
    """Draw animated player character with smooth pixel offset."""
    sprite = assets["player"][direction][anim_frame % 4]
    screen.blit(sprite, (gx * TILE_SIZE + ox, gy * TILE_SIZE + oy))


def draw_agents(screen, agents, assets, font):
    """Draw all AI agents with name labels."""
    for ag in agents:
        frames = assets[ag.sprite_key]
        sprite = frames[ag.direction][ag.anim_frame % 4]
        px = ag.gx * TILE_SIZE + ag.ox
        py = ag.gy * TILE_SIZE + ag.oy
        screen.blit(sprite, (px, py))
        # Name label above agent
        color = (100, 255, 100) if ag.mood > 0.1 else (255, 100, 100) if ag.mood < -0.1 else (200, 200, 200)
        label = font.render(f"{ag.name}", True, color)
        screen.blit(label, (px, py - 14))


def draw_mood_bar(screen, mood):
    """Draw mood bar at bottom. Green=positive, red=negative, gray=neutral."""
    bar_y = GRID_H * TILE_SIZE
    # background
    pygame.draw.rect(screen, (40, 40, 40), (0, bar_y, SCREEN_W, MOOD_BAR_H))

    # mood bar: width proportional to |mood|, color depends on sign
    bar_width = int(abs(mood) * (SCREEN_W // 2))
    center_x = SCREEN_W // 2
    if mood >= 0:
        color = (50, int(200 * mood + 55), 50)  # green
        pygame.draw.rect(screen, color, (center_x, bar_y + 4, bar_width, MOOD_BAR_H - 8))
    else:
        color = (int(-200 * mood + 55), 50, 50)  # red
        pygame.draw.rect(screen, color, (center_x - bar_width, bar_y + 4, bar_width, MOOD_BAR_H - 8))

    # center marker
    pygame.draw.line(screen, (200, 200, 200), (center_x, bar_y), (center_x, bar_y + MOOD_BAR_H), 2)


# --- Memory event descriptions ---
_BERRY_TEXTS = [
    "Found a tasty berry in the grass",
    "Picked up a delicious snack",
    "Discovered food — feeling nourished",
]
_THORN_TEXTS = [
    "Stepped on sharp thorns — it hurt",
    "Got scratched by brambles on the path",
    "Painful thorn prick while walking",
]
_NPC_POS_TEXTS = [
    "Had a friendly chat with a villager",
    "A kind stranger shared a warm greeting",
]
_NPC_NEG_TEXTS = [
    "A rude villager scowled and walked away",
    "Got into an unpleasant exchange with someone",
]


def check_tile_event(tile_map, px, py, mood, event_log, mem_sys):
    """Handle tile interaction. Returns updated mood."""
    tile = tile_map[py][px]
    if tile == BERRY:
        mood = min(1.0, mood + 0.2)
        tile_map[py][px] = GRASS
        msg = f"[+] Found berry! mood → {mood:.2f}"
        print(msg)
        event_log.append(msg)
        mem_sys.add(random.choice(_BERRY_TEXTS), valence=0.7)
    elif tile == THORN:
        mood = max(-1.0, mood - 0.3)
        tile_map[py][px] = GRASS
        msg = f"[-] Stepped on thorn! mood → {mood:.2f}"
        print(msg)
        event_log.append(msg)
        mem_sys.add(random.choice(_THORN_TEXTS), valence=-0.7)
    elif tile == NPC:
        delta = random.choice([-0.15, 0.1, 0.15])
        mood = max(-1.0, min(1.0, mood + delta))
        kind = "friendly chat" if delta > 0 else "rude encounter"
        msg = f"[NPC] {kind}! mood → {mood:.2f}"
        print(msg)
        event_log.append(msg)
        if delta > 0:
            mem_sys.add(random.choice(_NPC_POS_TEXTS), valence=0.5)
        else:
            mem_sys.add(random.choice(_NPC_NEG_TEXTS), valence=-0.5)
    return mood


def draw_memory_overlay(screen, recalled_text, font):
    """Draw the most recently recalled memory as a text overlay at top."""
    if not recalled_text:
        return
    # Semi-transparent background bar
    overlay = pygame.Surface((SCREEN_W, 28), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    screen.blit(overlay, (0, 0))
    text_surf = font.render(f"💭 {recalled_text}", True, (220, 220, 255))
    screen.blit(text_surf, (8, 4))


def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("MechInterp Grid World")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 22)

    assets = load_assets()
    tile_map = [row[:] for row in TILE_MAP]

    # Memory system for player (bias_strength=1.5 → moderate)
    mem_sys = MemorySystem(bias_strength=1.5)

    # AI agents with different personas
    agents = create_agents()
    agent_event_log = []

    # Player grid position and smooth pixel offset
    gx, gy = 1, 1
    ox, oy = 0.0, 0.0
    direction = DIR_DOWN
    anim_frame = 0
    moving = False

    mood = 0.0
    mood_decay = 0.002
    event_log = []

    # Memory recall state
    recalled_text = ""
    recall_timer = 0       # frames until next auto-recall
    RECALL_INTERVAL = 300  # every 5 seconds at 60fps

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r and mem_sys.memories:
                    # Manual recall with R key
                    results = mem_sys.recall("what happened recently", mood, k=1)
                    if results:
                        m, s = results[0]
                        recalled_text = f"{m.text} (score={s:.2f})"
                        print(f"[recall] mood={mood:.2f} → {recalled_text}")

        # Movement via held keys (smooth)
        if not moving:
            keys = pygame.key.get_pressed()
            dx, dy = 0, 0
            if keys[pygame.K_UP]:
                dy, direction = -1, DIR_UP
            elif keys[pygame.K_DOWN]:
                dy, direction = 1, DIR_DOWN
            elif keys[pygame.K_LEFT]:
                dx, direction = -1, DIR_LEFT
            elif keys[pygame.K_RIGHT]:
                dx, direction = 1, DIR_RIGHT

            if dx != 0 or dy != 0:
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < GRID_W and 0 <= ny < GRID_H and tile_map[ny][nx] != WALL:
                    gx, gy = nx, ny
                    ox, oy = -dx * TILE_SIZE, -dy * TILE_SIZE
                    moving = True
                    anim_frame = (anim_frame + 1) % 4
                    mood = check_tile_event(tile_map, gx, gy, mood, event_log, mem_sys)

        # Slide pixel offset toward zero
        if moving:
            if ox != 0:
                step = min(abs(ox), WALK_SPEED) * (1 if ox > 0 else -1)
                ox -= step
            if oy != 0:
                step = min(abs(oy), WALK_SPEED) * (1 if oy > 0 else -1)
                oy -= step
            if ox == 0 and oy == 0:
                moving = False

        # Auto-recall every RECALL_INTERVAL frames
        recall_timer += 1
        if recall_timer >= RECALL_INTERVAL and mem_sys.memories:
            recall_timer = 0
            results = mem_sys.recall("thinking about what happened", mood, k=1)
            if results:
                m, s = results[0]
                recalled_text = f"{m.text} (score={s:.2f})"
                print(f"[auto-recall] mood={mood:.2f} → {recalled_text}")

        # Mood decay
        if abs(mood) > 0.005:
            mood -= mood_decay * (1 if mood > 0 else -1)
            if abs(mood) < 0.005:
                mood = 0.0

        # Update AI agents
        for ag in agents:
            ag.update(tile_map, GRID_W, GRID_H, WALK_SPEED, TILE_SIZE,
                      agent_event_log)

        # Respawn berries/thorns
        if random.random() < 0.002:
            r, c = random.randint(1, GRID_H - 2), random.randint(1, GRID_W - 2)
            if tile_map[r][c] == GRASS:
                tile_map[r][c] = random.choice([BERRY, THORN])

        # Draw
        draw_grid(screen, tile_map, assets)
        draw_player(screen, gx, gy, ox, oy, assets, direction, anim_frame)
        draw_agents(screen, agents, assets, font)
        draw_memory_overlay(screen, recalled_text, font)
        draw_mood_bar(screen, mood)
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
