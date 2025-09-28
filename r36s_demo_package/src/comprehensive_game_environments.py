"""
Comprehensive Game Environments for R36S Console
Includes Snake, Breakout, CartPole, Grid World, and Maze environments
Compatible with both PufferLib and standalone usage
"""

import numpy as np
import pygame
import random
from typing import Tuple, Dict, Any, Optional
import gymnasium as gym
from gymnasium import spaces

class SnakeGame:
    """Classic Snake game optimized for R36S console"""
    
    def __init__(self, grid_size=20, screen_size=400):
        self.grid_size = grid_size
        self.screen_size = screen_size
        self.cell_size = screen_size // grid_size
        
        # Game state
        self.snake = [(grid_size//2, grid_size//2)]
        self.direction = (0, 1)  # Start moving right
        self.food = self._place_food()
        self.score = 0
        self.game_over = False
        
        # Colors for R36S display
        self.colors = {
            'black': (0, 0, 0),
            'green': (0, 255, 0),
            'red': (255, 0, 0),
            'white': (255, 255, 255)
        }
        
        # Initialize pygame for R36S
        pygame.init()
        self.screen = pygame.display.set_mode((screen_size, screen_size))
        pygame.display.set_caption("R36S Snake")
        self.clock = pygame.time.Clock()
    
    def _place_food(self):
        """Place food randomly, avoiding snake body"""
        while True:
            food = (random.randint(0, self.grid_size-1), random.randint(0, self.grid_size-1))
            if food not in self.snake:
                return food
    
    def step(self, action):
        """Execute one game step"""
        if self.game_over:
            return self._get_state(), -100, True, {}
        
        # Map actions: 0=up, 1=down, 2=left, 3=right
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        # Prevent moving backwards into body
        new_direction = directions[action]
        if len(self.snake) > 1:
            reverse = (-self.direction[0], -self.direction[1])
            if new_direction != reverse:
                self.direction = new_direction
        else:
            self.direction = new_direction
        
        # Move snake
        head_x, head_y = self.snake[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])
        
        # Check boundaries
        if (new_head[0] < 0 or new_head[0] >= self.grid_size or 
            new_head[1] < 0 or new_head[1] >= self.grid_size):
            self.game_over = True
            return self._get_state(), -100, True, {}
        
        # Check self collision
        if new_head in self.snake:
            self.game_over = True
            return self._get_state(), -100, True, {}
        
        self.snake.insert(0, new_head)
        
        # Check food collision
        reward = -1  # Small negative reward for time
        if new_head == self.food:
            self.score += 10
            reward = 100
            self.food = self._place_food()
        else:
            self.snake.pop()  # Remove tail
        
        return self._get_state(), reward, False, {'score': self.score}
    
    def _get_state(self):
        """Get current game state as numpy array"""
        state = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        
        # Mark snake body
        for segment in self.snake:
            state[segment[0], segment[1]] = 0.5
        
        # Mark snake head
        if self.snake:
            head = self.snake[0]
            state[head[0], head[1]] = 1.0
        
        # Mark food
        state[self.food[0], self.food[1]] = -1.0
        
        return state.flatten()
    
    def reset(self):
        """Reset game to initial state"""
        self.snake = [(self.grid_size//2, self.grid_size//2)]
        self.direction = (0, 1)
        self.food = self._place_food()
        self.score = 0
        self.game_over = False
        return self._get_state()
    
    def render(self):
        """Render game for R36S display"""
        self.screen.fill(self.colors['black'])
        
        # Draw snake
        for segment in self.snake:
            rect = pygame.Rect(segment[1] * self.cell_size, segment[0] * self.cell_size,
                             self.cell_size, self.cell_size)
            pygame.draw.rect(self.screen, self.colors['green'], rect)
        
        # Draw food
        food_rect = pygame.Rect(self.food[1] * self.cell_size, self.food[0] * self.cell_size,
                               self.cell_size, self.cell_size)
        pygame.draw.rect(self.screen, self.colors['red'], food_rect)
        
        pygame.display.flip()
        self.clock.tick(10)  # R36S appropriate framerate

class BreakoutGame:
    """Breakout/Arkanoid game for R36S console"""
    
    def __init__(self, width=400, height=300):
        self.width = width
        self.height = height
        
        # Game objects
        self.paddle_width = 60
        self.paddle_height = 10
        self.paddle_x = width // 2 - self.paddle_width // 2
        self.paddle_y = height - 30
        
        self.ball_size = 8
        self.ball_x = width // 2
        self.ball_y = height // 2
        self.ball_dx = 3
        self.ball_dy = -3
        
        # Bricks
        self.brick_width = 40
        self.brick_height = 15
        self.bricks = []
        self._create_bricks()
        
        self.score = 0
        self.game_over = False
        
        # R36S display setup
        pygame.init()
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("R36S Breakout")
        self.clock = pygame.time.Clock()
    
    def _create_bricks(self):
        """Create brick wall"""
        rows, cols = 6, 10
        for row in range(rows):
            for col in range(cols):
                x = col * self.brick_width
                y = row * self.brick_height + 50
                self.bricks.append({'x': x, 'y': y, 'active': True})
    
    def step(self, action):
        """Execute game step: 0=left, 1=stay, 2=right"""
        if self.game_over:
            return self._get_state(), 0, True, {}
        
        # Move paddle
        if action == 0:  # Left
            self.paddle_x = max(0, self.paddle_x - 8)
        elif action == 2:  # Right
            self.paddle_x = min(self.width - self.paddle_width, self.paddle_x + 8)
        
        # Move ball
        self.ball_x += self.ball_dx
        self.ball_y += self.ball_dy
        
        # Ball collision with walls
        if self.ball_x <= 0 or self.ball_x >= self.width - self.ball_size:
            self.ball_dx = -self.ball_dx
        if self.ball_y <= 0:
            self.ball_dy = -self.ball_dy
        
        # Ball collision with paddle
        if (self.ball_y + self.ball_size >= self.paddle_y and
            self.ball_x >= self.paddle_x and
            self.ball_x <= self.paddle_x + self.paddle_width):
            self.ball_dy = -abs(self.ball_dy)  # Always bounce up
            
            # Add angle based on hit position
            hit_pos = (self.ball_x - self.paddle_x) / self.paddle_width
            self.ball_dx = 3 * (hit_pos - 0.5) * 2
        
        # Ball collision with bricks
        reward = 0
        ball_rect = pygame.Rect(self.ball_x, self.ball_y, self.ball_size, self.ball_size)
        
        for brick in self.bricks:
            if brick['active']:
                brick_rect = pygame.Rect(brick['x'], brick['y'], self.brick_width, self.brick_height)
                if ball_rect.colliderect(brick_rect):
                    brick['active'] = False
                    self.ball_dy = -self.ball_dy
                    self.score += 10
                    reward = 50
                    break
        
        # Check game over conditions
        if self.ball_y > self.height:
            self.game_over = True
            reward = -100
        
        # Check win condition
        if all(not brick['active'] for brick in self.bricks):
            reward = 500
            self.game_over = True
        
        return self._get_state(), reward, self.game_over, {'score': self.score}
    
    def _get_state(self):
        """Get simplified state representation"""
        state = np.array([
            self.paddle_x / self.width,
            self.ball_x / self.width,
            self.ball_y / self.height,
            self.ball_dx / 5.0,
            self.ball_dy / 5.0
        ], dtype=np.float32)
        
        # Add brick information (simplified)
        active_bricks = sum(1 for brick in self.bricks if brick['active'])
        state = np.append(state, active_bricks / len(self.bricks))
        
        return state
    
    def reset(self):
        """Reset game"""
        self.paddle_x = self.width // 2 - self.paddle_width // 2
        self.ball_x = self.width // 2
        self.ball_y = self.height // 2
        self.ball_dx = 3
        self.ball_dy = -3
        self.score = 0
        self.game_over = False
        
        for brick in self.bricks:
            brick['active'] = True
        
        return self._get_state()
    
    def render(self):
        """Render for R36S"""
        self.screen.fill((0, 0, 0))
        
        # Draw paddle
        pygame.draw.rect(self.screen, (255, 255, 255),
                        (self.paddle_x, self.paddle_y, self.paddle_width, self.paddle_height))
        
        # Draw ball
        pygame.draw.circle(self.screen, (255, 255, 0),
                          (int(self.ball_x), int(self.ball_y)), self.ball_size // 2)
        
        # Draw bricks
        for brick in self.bricks:
            if brick['active']:
                pygame.draw.rect(self.screen, (255, 0, 0),
                               (brick['x'], brick['y'], self.brick_width, self.brick_height))
        
        pygame.display.flip()
        self.clock.tick(60)

class MazeEnvironment:
    """Maze navigation environment for R36S"""
    
    def __init__(self, size=15):
        self.size = size
        self.maze = self._generate_maze()
        self.player_pos = (1, 1)
        self.goal_pos = (size-2, size-2)
        self.steps = 0
        self.max_steps = size * size * 2
    
    def _generate_maze(self):
        """Generate random maze using recursive backtracking"""
        maze = np.ones((self.size, self.size), dtype=np.int32)  # 1 = wall
        
        def carve(x, y):
            maze[x, y] = 0  # 0 = path
            directions = [(0, 2), (2, 0), (0, -2), (-2, 0)]
            random.shuffle(directions)
            
            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                if 0 < nx < self.size-1 and 0 < ny < self.size-1 and maze[nx, ny] == 1:
                    maze[x + dx//2, y + dy//2] = 0
                    carve(nx, ny)
        
        carve(1, 1)
        maze[self.size-2, self.size-2] = 0  # Ensure goal is reachable
        return maze
    
    def step(self, action):
        """Move in maze: 0=up, 1=down, 2=left, 3=right"""
        self.steps += 1
        
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dx, dy = directions[action]
        
        new_x = self.player_pos[0] + dx
        new_y = self.player_pos[1] + dy
        
        reward = -1  # Time penalty
        
        # Check bounds and walls
        if (0 <= new_x < self.size and 0 <= new_y < self.size and 
            self.maze[new_x, new_y] == 0):
            self.player_pos = (new_x, new_y)
            
            # Check if reached goal
            if self.player_pos == self.goal_pos:
                reward = 100
                return self._get_state(), reward, True, {'success': True}
        
        # Check timeout
        if self.steps >= self.max_steps:
            return self._get_state(), -50, True, {'success': False}
        
        return self._get_state(), reward, False, {}
    
    def _get_state(self):
        """Get state representation"""
        # Create local view around player
        view_size = 7
        half_view = view_size // 2
        
        state = np.zeros((view_size, view_size), dtype=np.float32)
        
        px, py = self.player_pos
        for i in range(view_size):
            for j in range(view_size):
                world_x = px - half_view + i
                world_y = py - half_view + j
                
                if 0 <= world_x < self.size and 0 <= world_y < self.size:
                    state[i, j] = self.maze[world_x, world_y]
                else:
                    state[i, j] = 1  # Wall outside bounds
        
        # Mark player position
        state[half_view, half_view] = 0.5
        
        # Mark goal if visible
        gx, gy = self.goal_pos
        if abs(gx - px) <= half_view and abs(gy - py) <= half_view:
            state[gx - px + half_view, gy - py + half_view] = -1
        
        return state.flatten()
    
    def reset(self):
        """Reset maze"""
        self.maze = self._generate_maze()
        self.player_pos = (1, 1)
        self.goal_pos = (self.size-2, self.size-2)
        self.steps = 0
        return self._get_state()

# Gymnasium Environment Wrappers
class SnakeEnv(gym.Env):
    """Gymnasium wrapper for Snake game"""
    
    def __init__(self, grid_size=10):
        super().__init__()
        self.game = SnakeGame(grid_size=grid_size, screen_size=200)
        
        self.action_space = spaces.Discrete(4)  # up, down, left, right
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, 
            shape=(grid_size * grid_size,), 
            dtype=np.float32
        )
    
    def step(self, action):
        obs, reward, done, info = self.game.step(action)
        return obs, reward, done, False, info
    
    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        obs = self.game.reset()
        return obs, {}
    
    def render(self, mode='rgb_array'):
        self.game.render()
        return None

class BreakoutEnv(gym.Env):
    """Gymnasium wrapper for Breakout game"""
    
    def __init__(self):
        super().__init__()
        self.game = BreakoutGame()
        
        self.action_space = spaces.Discrete(3)  # left, stay, right
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(6,),
            dtype=np.float32
        )
    
    def step(self, action):
        obs, reward, done, info = self.game.step(action)
        return obs, reward, done, False, info
    
    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        obs = self.game.reset()
        return obs, {}

class MazeEnv(gym.Env):
    """Gymnasium wrapper for Maze environment"""
    
    def __init__(self, size=11):
        super().__init__()
        self.game = MazeEnvironment(size=size)
        
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(49,),  # 7x7 view
            dtype=np.float32
        )
    
    def step(self, action):
        obs, reward, done, info = self.game.step(action)
        return obs, reward, done, False, info
    
    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        obs = self.game.reset()
        return obs, {}

# Environment factory for easy creation
def make_environment(env_name, **kwargs):
    """Create environment by name"""
    environments = {
        'snake': SnakeEnv,
        'breakout': BreakoutEnv, 
        'maze': MazeEnv,
        'cartpole': lambda: gym.make('CartPole-v1')
    }
    
    if env_name.lower() in environments:
        return environments[env_name.lower()](**kwargs)
    else:
        raise ValueError(f"Unknown environment: {env_name}")

if __name__ == "__main__":
    # Test environments
    print("Testing R36S Game Environments...")
    
    # Test Snake
    env = make_environment('snake', grid_size=8)
    obs, _ = env.reset()
    print(f"Snake observation space: {obs.shape}")
    
    # Test Breakout
    env = make_environment('breakout')
    obs, _ = env.reset()
    print(f"Breakout observation space: {obs.shape}")
    
    # Test Maze
    env = make_environment('maze', size=9)
    obs, _ = env.reset()
    print(f"Maze observation space: {obs.shape}")
    
    print("All environments initialized successfully!")
