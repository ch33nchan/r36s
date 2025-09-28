import os
os.environ['TINYGRAD_METAL'] = '0'  # Force CPU only

from tinygrad import Tensor
import random
import json
import numpy as np

class ManualTinyGradDQN:
    def __init__(self, obs_size=10, action_size=4, hidden_size=64):
        print("Creating Manual TinyGrad DQN (bypassing complex gradients)...")
        
        # Smaller network to avoid gradient issues
        self.obs_size = obs_size
        self.action_size = action_size
        self.hidden_size = hidden_size
        
        # Initialize weights manually
        self.w1 = Tensor.uniform(obs_size, hidden_size) * 0.1
        self.b1 = Tensor.zeros(hidden_size)
        self.w2 = Tensor.uniform(hidden_size, action_size) * 0.1
        self.b2 = Tensor.zeros(action_size)
        
        self.w1.requires_grad = True
        self.b1.requires_grad = True
        self.w2.requires_grad = True
        self.b2.requires_grad = True
        
        self.lr = 0.01
        self.epsilon = 0.1
        self.gamma = 0.99
        
        print(f"Manual Network: {obs_size} -> {hidden_size} -> {action_size}")
        print("Manual TinyGrad DQN initialized")
    
    def forward(self, x):
        # Simple forward pass
        h = (x @ self.w1 + self.b1).relu()
        return h @ self.w2 + self.b2
    
    def get_action(self, obs, epsilon=None):
        """Get action with optional epsilon parameter"""
        if epsilon is None:
            epsilon = self.epsilon
        
        if random.random() < epsilon:
            return random.randint(0, self.action_size - 1)
        
        # Pad observation
        if len(obs) < self.obs_size:
            obs = obs + [0.0] * (self.obs_size - len(obs))
        elif len(obs) > self.obs_size:
            obs = obs[:self.obs_size]
        
        x = Tensor([obs])
        q_vals = self.forward(x)
        return int(q_vals.numpy().flatten().argmax())
    
    def manual_train_step(self, obs, action, reward, next_obs, done):
        """Manual training step with simple gradient updates"""
        
        # Prepare data
        if len(obs) < self.obs_size:
            obs = obs + [0.0] * (self.obs_size - len(obs))
        if len(next_obs) < self.obs_size:
            next_obs = next_obs + [0.0] * (self.obs_size - len(next_obs))
        
        # Convert to numpy for manual computation
        obs_np = np.array(obs, dtype=np.float32)
        next_obs_np = np.array(next_obs, dtype=np.float32)
        
        # Forward pass (numpy)
        h1 = np.maximum(0, obs_np @ self.w1.numpy() + self.b1.numpy())
        q_vals = h1 @ self.w2.numpy() + self.b2.numpy()
        current_q = q_vals[action]
        
        # Target computation
        if done:
            target = reward
        else:
            h1_next = np.maximum(0, next_obs_np @ self.w1.numpy() + self.b1.numpy())
            q_vals_next = h1_next @ self.w2.numpy() + self.b2.numpy()
            target = reward + self.gamma * np.max(q_vals_next)
        
        # Manual gradient computation (simplified)
        td_error = current_q - target
        
        # Manual weight updates (simple gradient descent)
        grad_scale = self.lr * td_error
        
        # Update output layer
        w2_grad = grad_scale * h1.reshape(-1, 1)
        b2_grad = grad_scale
        
        # Update hidden layer (simplified)
        w1_grad = grad_scale * 0.01 * np.outer(obs_np, h1)
        b1_grad = grad_scale * 0.01 * h1
        
        # Apply updates
        self.w2 = Tensor(self.w2.numpy() - w2_grad * 0.1)
        self.b2 = Tensor(self.b2.numpy() - b2_grad * 0.1)
        self.w1 = Tensor(self.w1.numpy() - w1_grad * 0.1)
        self.b1 = Tensor(self.b1.numpy() - b1_grad * 0.1)
        
        # Set requires_grad again
        self.w1.requires_grad = True
        self.b1.requires_grad = True
        self.w2.requires_grad = True
        self.b2.requires_grad = True
        
        return float(td_error ** 2)
    
    def train_step(self, obs, action, reward, next_obs, done):
        """Alias for compatibility"""
        return self.manual_train_step(obs, action, reward, next_obs, done)
    
    def save_for_console(self, filepath):
        """Save weights for console"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        weights = {
            'w1': self.w1.numpy().tolist(),
            'b1': self.b1.numpy().tolist(),
            'w2': self.w2.numpy().tolist(),
            'b2': self.b2.numpy().tolist(),
            'obs_size': self.obs_size,
            'action_size': self.action_size,
            'hidden_size': self.hidden_size,
            'framework': 'tinygrad_manual',
            'epsilon': self.epsilon
        }
        
        with open(filepath, 'w') as f:
            json.dump(weights, f)
        
        file_size = os.path.getsize(filepath) / 1024
        print(f"Manual TinyGrad weights saved: {filepath} ({file_size:.1f} KB)")
        return filepath

def test_manual_tinygrad():
    print("Testing Manual TinyGrad Implementation...")
    
    agent = ManualTinyGradDQN(obs_size=10, action_size=4, hidden_size=32)
    
    # Test with and without epsilon parameter
    obs = [random.random() for _ in range(10)]
    
    action1 = agent.get_action(obs)  # Use default epsilon
    action2 = agent.get_action(obs, epsilon=0.5)  # Override epsilon
    
    print(f"Action with default epsilon: {action1}")
    print(f"Action with epsilon=0.5: {action2}")
    
    # Training loop
    for episode in range(200):
        obs = [random.random() for _ in range(10)]
        action = agent.get_action(obs)
        next_obs = [random.random() for _ in range(10)]
        reward = random.random() * 10 - 5
        done = random.random() < 0.1
        
        loss = agent.manual_train_step(obs, action, reward, next_obs, done)
        
        if episode % 40 == 0:
            print(f"Episode {episode}: Action={action}, Loss={loss:.6f}")
    
    # Save weights
    weights_file = agent.save_for_console("models/tinygrad_manual_weights.json")
    
    print("Manual TinyGrad implementation completed successfully!")
    return weights_file

if __name__ == "__main__":
    test_manual_tinygrad()
