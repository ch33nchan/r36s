from tinygrad import Tensor
from tinygrad.nn import Linear
from tinygrad.nn.optim import Adam
import random
import json
import os

class TinyGradConsoleDQN:
    def __init__(self, obs_size=10, action_size=4, hidden_size=128):
        print("Initializing TinyGrad Console DQN...")
        
        # Create network layers
        self.fc1 = Linear(obs_size, hidden_size)
        self.fc2 = Linear(hidden_size, hidden_size)  
        self.fc3 = Linear(hidden_size, action_size)
        
        # Collect parameters from layers (weight and bias attributes)
        params = [
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
            self.fc3.weight, self.fc3.bias
        ]
        
        self.optimizer = Adam(params, lr=0.001)
        
        # RL parameters
        self.epsilon = 0.1
        self.gamma = 0.99
        self.obs_size = obs_size
        self.action_size = action_size
        
        print(f"Network: {obs_size} -> {hidden_size} -> {hidden_size} -> {action_size}")
        print("TinyGrad Console DQN initialized successfully")
    
    def forward(self, x):
        x = self.fc1(x).relu()
        x = self.fc2(x).relu()
        return self.fc3(x)
    
    def get_action(self, obs):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        # Pad observation to correct size
        if len(obs) < self.obs_size:
            obs = obs + [0.0] * (self.obs_size - len(obs))
        elif len(obs) > self.obs_size:
            obs = obs[:self.obs_size]
        
        x = Tensor([obs])
        q_values = self.forward(x)
        return int(q_values.numpy().argmax())
    
    def train_step(self, obs, action, reward, next_obs, done):
        # Prepare observations
        if len(obs) < self.obs_size:
            obs = obs + [0.0] * (self.obs_size - len(obs))
        if len(next_obs) < self.obs_size:
            next_obs = next_obs + [0.0] * (self.obs_size - len(next_obs))
        
        # Convert to tensors
        state = Tensor([obs])
        next_state = Tensor([next_obs])
        
        # Current Q-value
        current_q_values = self.forward(state)
        current_q = current_q_values[0, action]
        
        # Target Q-value computation
        if done:
            target_q = Tensor([reward])
        else:
            # Compute target
            next_q_values = self.forward(next_state)
            max_next_q = next_q_values.max()
            target_q = Tensor([reward + self.gamma * float(max_next_q.numpy())])
        
        # Loss computation - MUST be scalar
        loss = (current_q - target_q.detach()).pow(2).mean()
        
        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return float(loss.numpy())
    
    def save_for_console(self, filepath):
        """Save model weights for R36S console deployment"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        weights = {
            'fc1_weight': self.fc1.weight.numpy().tolist(),
            'fc1_bias': self.fc1.bias.numpy().tolist(),
            'fc2_weight': self.fc2.weight.numpy().tolist(),
            'fc2_bias': self.fc2.bias.numpy().tolist(),
            'fc3_weight': self.fc3.weight.numpy().tolist(),
            'fc3_bias': self.fc3.bias.numpy().tolist(),
            'obs_size': self.obs_size,
            'action_size': self.action_size,
            'hidden_size': 128,
            'framework': 'tinygrad'
        }
        
        with open(filepath, 'w') as f:
            json.dump(weights, f)
        
        file_size = os.path.getsize(filepath) / 1024
        print(f"Console weights saved: {filepath} ({file_size:.1f} KB)")
        return filepath

def test_tinygrad_console():
    print("Testing TinyGrad Console DQN...")
    
    agent = TinyGradConsoleDQN(obs_size=10, action_size=4)
    
    # Test training loop
    for episode in range(100):
        obs = [random.random() for _ in range(10)]
        action = agent.get_action(obs)
        next_obs = [random.random() for _ in range(10)]
        reward = random.random() * 10 - 5
        done = random.random() < 0.1
        
        loss = agent.train_step(obs, action, reward, next_obs, done)
        
        if episode % 20 == 0:
            print(f"Episode {episode}: Action={action}, Loss={loss:.6f}")
    
    # Save for console
    weights_file = agent.save_for_console("models/tinygrad_console_weights.json")
    
    print("TinyGrad Console DQN test completed successfully")
    return weights_file

if __name__ == "__main__":
    test_tinygrad_console()
