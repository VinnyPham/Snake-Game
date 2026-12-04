"""
display.py - Pygame display for AI Snake.

Author: Vinny Pham

The renderer only *draws* a SnakeGame; it never changes the game rules.
Any agent with a get_action(game) method can be watched with `watch()`.

Keys while watching:
    SPACE  pause / resume
    UP / DOWN  speed up / slow down
    ESC or close window  quit
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import pygame

from snake_game import Action, Direction, Point, SnakeGame

# Colors
BG = (18, 18, 24)
GRID = (32, 32, 42)
HEAD = (80, 220, 120)
BODY = (40, 160, 80)
FOOD = (230, 70, 70)
TEXT = (235, 235, 235)
PATH = (90, 140, 255)

INFO_BAR = 36


class SnakeDisplay:
    def __init__(self, game: SnakeGame, cell_size: int = 24,
                 title: str = "AI Snake"):
        pygame.init()
        self.game = game
        self.cell = cell_size
        self.screen = pygame.display.set_mode(
            (game.width * cell_size, game.height * cell_size + INFO_BAR))
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("consolas,menlo,monospace", 18)
        self.clock = pygame.time.Clock()

    def _rect(self, p: Point, pad: int = 1) -> pygame.Rect:
        return pygame.Rect(p.x * self.cell + pad, p.y * self.cell + INFO_BAR + pad,
                           self.cell - 2 * pad, self.cell - 2 * pad)

    def draw(self, info: str = "", path: Optional[Sequence[Point]] = None) -> None:
        """Draw the board. `path` lets the search agents show their planned route."""
        g, s = self.game, self.screen
        s.fill(BG)
        for x in range(g.width):
            for y in range(g.height):
                pygame.draw.rect(s, GRID, self._rect(Point(x, y), pad=0), 1)
        if path:
            for p in path:
                pygame.draw.rect(s, PATH, self._rect(p, pad=self.cell // 3))
        if g.food:
            pygame.draw.ellipse(s, FOOD, self._rect(g.food, pad=3))
        for i, p in enumerate(g.snake):
            pygame.draw.rect(s, HEAD if i == 0 else BODY, self._rect(p),
                             border_radius=4)
        text = f"Score: {g.score}   Steps: {g.steps}   {info}"
        s.blit(self.font.render(text, True, TEXT), (8, 8))
        pygame.display.flip()

    def close(self) -> None:
        pygame.quit()


def watch(game: SnakeGame, get_action: Callable[[SnakeGame], int],
          n_games: int = 5, fps: int = 15, label: str = "",
          get_path: Optional[Callable[[], Sequence[Point]]] = None) -> list:
    """Watch an agent play `n_games` games. Returns the list of scores."""
    disp = SnakeDisplay(game, title=f"AI Snake - {label}")
    scores, paused = [], False
    try:
        for g in range(1, n_games + 1):
            game.reset()
            while not game.game_over:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return scores
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return scores
                        if event.key == pygame.K_SPACE:
                            paused = not paused
                        if event.key == pygame.K_UP:
                            fps = min(240, fps + 5)
                        if event.key == pygame.K_DOWN:
                            fps = max(1, fps - 5)
                if not paused:
                    game.step(get_action(game))
                path = get_path() if get_path else None
                disp.draw(f"{label}  Game {g}/{n_games}  FPS {fps}", path)
                disp.clock.tick(fps)
            scores.append(game.score)
            print(f"Game {g}: score={game.score} steps={game.steps} "
                  f"({game.death_reason})")
            pygame.time.wait(600)
    finally:
        disp.close()
    return scores


def play_human(width: int = 20, height: int = 20, fps: int = 10) -> int:
    """Play Snake yourself with the arrow keys (useful for testing the game)."""
    game = SnakeGame(width, height)
    disp = SnakeDisplay(game, title="AI Snake - Human")
    keymap = {pygame.K_UP: Direction.UP, pygame.K_DOWN: Direction.DOWN,
              pygame.K_LEFT: Direction.LEFT, pygame.K_RIGHT: Direction.RIGHT}
    try:
        while not game.game_over:
            action = Action.STRAIGHT
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return game.score
                if event.type == pygame.KEYDOWN and event.key in keymap:
                    action = game.action_for_direction(keymap[event.key])
            game.step(action)
            disp.draw("Arrow keys to move")
            disp.clock.tick(fps)
        print(f"Game over! Score: {game.score} ({game.death_reason})")
        pygame.time.wait(1500)
    finally:
        disp.close()
    return game.score


if __name__ == "__main__":
    play_human()
