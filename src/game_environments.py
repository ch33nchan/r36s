import random
import numpy as np
import time

class SnakeGame:
    def __init__(self, size=12):
        self.size = size
        self.reset()
    
    def reset(self):
        center = self.size // 2
        self.snake = [(center, center)]
        self.food = self._place_food()
        self.direction = (0, 1)  # Right
        self.score = 0
        self.steps = 0
        return self._get_state()
    
    def _place_food(self):
        while True:
            pos = (random.randint(0, self.size-1), random.randint(0, self.size-1))
            if pos not in self.snake:
                return pos
    
    def _get_state(self):
        head = self.snake[0]
        # Enhanced state representation
        state = [
            head[0] / self.size,          # Head X
            head[1] / self.size,          # Head Y
            self.food[0] / self.size,     # Food X
            self.food[1] / self.size,     # Food Y
            self.direction[0],            # Direction X
            self.direction[1],            # Direction Y
            len(self.snake) / 100.0,      # Snake length
            self.score / 1000.0,          # Score
            0.0, 0.0                      # Padding
        ]
        return state
    
    def step(self, action):
        # Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        old_direction = self.direction
        self.direction = directions[action]
        
        # Prevent 180-degree turns
        if (self.direction[0] == -old_direction[0] and 
            self.direction[1] == -old_direction[1]):
            self.direction = old_direction
        
        # Move snake
        head = self.snake[0]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])
        
        # Check boundaries and collision
        if (new_head[0] < 0 or new_head[0] >= self.size or
            new_head[1] < 0 or new_head[1] >= self.size or
            new_head in self.snake):
            return self._get_state(), -100, True, {}
        
        self.snake.insert(0, new_head)
        
        # Check food
        reward = -0.1  # Small penalty for time
        if new_head == self.food:
            self.score += 10
            self.food = self._place_food()
            reward = 50  # Big reward for food
        else:
            self.snake.pop()
        
        self.steps += 1
        done = self.steps > 500 or len(self.snake) >= self.size * self.size // 2
        
        return self._get_state(), reward, done, {}
    
    def render(self):
        print(f"\nSnake Game - Score: {self.score}, Length: {len(self.snake)}")
        for i in range(self.size):
            row = ""
            for j in range(self.size):
                if (i, j) == self.snake[0]:
                    row += "S "  # Snake head
                elif (i, j) in self.snake:
                    row += "s "  # Snake body
                elif (i, j) == self.food:
                    row += "F "  # Food
                else:
                    row += ". "
            print(row)

class BreakoutGame:
    def __init__(self, width=12, height=8):
        self.width = width
        self.height = height
        self.reset()
    
    def reset(self):
        # Paddle
        self.paddle_x = self.width // 2
        self.paddle_width = 2
        
        # Ball
        self.ball_x = self.width // 2
        self.ball_y = self.height - 2
        self.ball_vx = random.choice([-1, 1])
        self.ball_vy = -1
        
        # Bricks
        self.bricks = set()
        for row in range(2, 5):  # 3 rows of bricks
            for col in range(self.width):
                self.bricks.add((row, col))
        
        self.score = 0
        self.steps = 0
        return self._get_state()
    
    def _get_state(self):
        return [
            self.paddle_x / self.width,
            self.ball_x / self.width,
            self.ball_y / self.height,
            self.ball_vx,
            self.ball_vy,
            len(self.bricks) / 36.0,  # Max bricks
            self.score / 1000.0,
            0.0, 0.0, 0.0
        ]
    
    def step(self, action):
        # Actions: 0=LEFT, 1=STAY, 2=RIGHT
        if action == 0 and self.paddle_x > 0:
            self.paddle_x -= 1
        elif action == 2 and self.paddle_x < self.width - self.paddle_width:
            self.paddle_x += 1
        
        # Move ball
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy
        
        reward = 0.1  # Small reward for staying alive
        
        # Ball physics
        if self.ball_x <= 0 or self.ball_x >= self.width - 1:
            self.ball_vx = -self.ball_vx
        
        if self.ball_y <= 0:
            self.ball_vy = -self.ball_vy
        
        # Paddle collision
        if (self.ball_y >= self.height - 2 and 
            self.paddle_x <= self.ball_x <= self.paddle_x + self.paddle_width):
            self.ball_vy = -abs(self.ball_vy)
            reward = 1
        
        # Brick collision
        ball_pos = (int(self.ball_y), int(self.ball_x))
        if ball_pos in self.bricks:
            self.bricks.remove(ball_pos)
            self.ball_vy = -self.ball_vy
            self.score += 10
            reward = 10
        
        # Check game end
        done = False
        if self.ball_y >= self.height:
            reward = -50  # Penalty for losing ball
            done = True
        elif len(self.bricks) == 0:
            reward = 100  # Bonus for clearing all bricks
            done = True
        
        self.steps += 1
        if self.steps > 1000:
            done = True
        
        return self._get_state(), reward, done, {}
    
    def render(self):
        print(f"\nBreakout - Score: {self.score}, Bricks: {len(self.bricks)}")
        for i in range(self.height):
            row = ""
            for j in range(self.width):
                if (i, j) in self.bricks:
                    row += "B "
                elif i == int(self.ball_y) and j == int(self.ball_x):
                    row += "O "
                elif (i == self.height - 1 and 
                      self.paddle_x <= j <= self.paddle_x + self.paddle_width):
                    row += "P "
                else:
                    row += ". "
            print(row)

class CartPoleGame:
    def __init__(self):
        self.reset()
    
    def reset(self):
        # State: [x, x_dot, theta, theta_dot]
        self.state = np.array([
            random.uniform(-0.1, 0.1),  # Cart position
            0.0,                        # Cart velocity
            random.uniform(-0.1, 0.1),  # Pole angle
            0.0                         # Pole angular velocity
        ])
        self.steps = 0
        return self._get_state()
    
    def _get_state(self):
        # Normalize and pad to 10 elements
        normalized = self.state / np.array([2.4, 3.0, 0.2, 3.0])  # Normalization
        return normalized.tolist() + [0.0] * 6  # Pad to 10
    
    def step(self, action):
        # Actions: 0=LEFT, 1=RIGHT
        force = 10.0 if action == 1 else -10.0
        
        x, x_dot, theta, theta_dot = self.state
        
        # Physics simulation
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        
        temp = (force + 0.5 * theta_dot**2 * sin_theta) / 1.1
        theta_acc = (9.8 * sin_theta - cos_theta * temp) / (0.5 * (4.0/3.0 - cos_theta**2 / 1.1))
        x_acc = temp - 0.05 * theta_acc * cos_theta / 1.1
        
        # Update state
        dt = 0.02
        x += dt * x_dot
        x_dot += dt * x_acc
        theta += dt * theta_dot
        theta_dot += dt * theta_acc
        
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1
        
        # Check termination
        done = (abs(x) > 2.4 or abs(theta) > 0.2 or self.steps >= 500)
        reward = 1.0 if not done else 0.0
        
        return self._get_state(), reward, done, {}
    
    def render(self):
        x, _, theta, _ = self.state
        print(f"\nCartPole - Step: {self.steps}, Position: {x:.2f}, Angle: {theta:.2f}")

def create_game_suite():
    """Create a suite of games for training"""
    games = {
        'snake': SnakeGame(12),
        'breakout': BreakoutGame(12, 8),
        'cartpole': CartPoleGame()
    }
    return games

def demo_games():
    print("Demonstrating Game Suite...")
    
    games = create_game_suite()
    
    for name, game in games.items():
        print(f"\n{'='*40}")
        print(f"DEMO: {name.upper()}")
        print(f"{'='*40}")
        
        obs = game.reset()
        game.render()
        
        for step in range(5):
            action = random.randint(0, 3 if name == 'snake' else 2)
            obs, reward, done, _ = game.step(action)
            print(f"Step {step+1}: Action={action}, Reward={reward:.2f}, Done={done}")
            
            if done:
                break
            
            time.sleep(0.5)

if __name__ == "__main__":
    demo_games()
