import json
import random
import numpy as np

class TinyGradConsoleInference:
    def __init__(self, weights_file):
        print("Loading TinyGrad weights for console inference...")
        
        with open(weights_file, 'r') as f:
            self.weights = json.load(f)
        
        # Extract network parameters
        self.w1 = np.array(self.weights['w1'], dtype=np.float32)
        self.b1 = np.array(self.weights['b1'], dtype=np.float32)
        self.w2 = np.array(self.weights['w2'], dtype=np.float32)
        self.b2 = np.array(self.weights['b2'], dtype=np.float32)
        
        self.obs_size = self.weights['obs_size']
        self.action_size = self.weights['action_size']
        self.hidden_size = self.weights['hidden_size']
        
        print(f"Console Network: {self.obs_size} -> {self.hidden_size} -> {self.action_size}")
        print("TinyGrad Console Inference ready!")
    
    def forward(self, obs):
        """Pure numpy forward pass for console"""
        # Pad observation
        if len(obs) < self.obs_size:
            obs = obs + [0.0] * (self.obs_size - len(obs))
        elif len(obs) > self.obs_size:
            obs = obs[:self.obs_size]
        
        # Convert to numpy
        x = np.array(obs, dtype=np.float32)
        
        # Forward pass
        h = np.maximum(0, x @ self.w1 + self.b1)  # ReLU
        q_vals = h @ self.w2 + self.b2
        
        return q_vals
    
    def get_action(self, obs, epsilon=0.0):
        """Get action from observation"""
        if random.random() < epsilon:
            return random.randint(0, self.action_size - 1)
        
        q_vals = self.forward(obs)
        return int(np.argmax(q_vals))
    
    def get_q_values(self, obs):
        """Get Q-values for observation"""
        return self.forward(obs)

def test_console_inference():
    print("Testing TinyGrad Console Inference...")
    
    # Load the trained weights
    inference = TinyGradConsoleInference("models/tinygrad_manual_weights.json")
    
    # Test inference
    for i in range(10):
        obs = [random.random() for _ in range(10)]
        action = inference.get_action(obs)
        q_vals = inference.get_q_values(obs)
        
        print(f"Test {i+1}: Action={action}, Q-vals=[{q_vals[0]:.3f}, {q_vals[1]:.3f}, {q_vals[2]:.3f}, {q_vals[3]:.3f}]")
    
    print("Console inference test completed successfully!")

if __name__ == "__main__":
    test_console_inference()
