"""
Complete PufferLib + TinyGrad Agent - WORKING VERSION
The final working agent with real PufferLib integration and complex TinyGrad operations
"""

import pufferlib
import gymnasium as gym
from tinygrad import Tensor
from tinygrad.nn import Linear
from tinygrad.nn.optim import Adam
import numpy as np
import time
import json
import os
from collections import deque

# Import the working system from the complete_working_system.py
# This preserves the final working implementation
from complete_working_system import CompletePufferLibSystem, WorkingTinyGradDQN, NumpyEncoder

class PufferLibTinyGradAgent:
    """
    Complete agent combining PufferLib and TinyGrad for R36S deployment
    This is the final working version with all features
    """
    
    def __init__(self, env_name="CartPole-v1", num_envs=8):
        self.system = CompletePufferLibSystem(env_name, num_envs)
        print("Complete PufferLib + TinyGrad Agent initialized")
    
    def train(self, num_steps=5000, num_iterations=300):
        """Train the agent"""
        exp_results = self.system.collect_experience(num_steps)
        train_results = self.system.train_network(num_iterations)
        return exp_results, train_results
    
    def evaluate(self, num_episodes=10):
        """Evaluate agent performance"""
        return self.system.benchmark_performance(num_episodes)
    
    def save(self, filepath):
        """Save complete system"""
        return self.system.save_system_fixed(filepath)
    
    def get_action(self, obs, epsilon=0.0):
        """Get action from observation"""
        return self.system.dqn.get_action(obs, epsilon)

if __name__ == "__main__":
    print("Testing Complete PufferLib + TinyGrad Agent...")
    agent = PufferLibTinyGradAgent()
    print("Agent created successfully!")
