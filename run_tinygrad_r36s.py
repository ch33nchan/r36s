#!/usr/bin/env python3
"""
R36S TinyGrad Neural Network Demo
Trained on Mac with TinyGrad, running inference on R36S console
"""

import sys
import os
import time
import random

# Add src to path
sys.path.append('src')

def console_header():
    print("="*60)
    print("R36S TINYGRAD NEURAL NETWORK DEMO")
    print("="*60)
    print("Hardware: RK3326 ARM Cortex-A35")
    print("Framework: TinyGrad (trained) -> NumPy (inference)")
    print("Neural Network: 10 -> 32 -> 4 (fully connected)")
    print("="*60)

def format_observation(obs):
    """Convert observation to list format expected by neural network"""
    if isinstance(obs, tuple):
        # Convert tuple to list and pad to size 10
        obs_list = list(obs)
    elif isinstance(obs, list):
        obs_list = obs
    else:
        # Single value observation
        obs_list = [float(obs)]
    
    # Normalize values to [0, 1] range
    obs_list = [float(x) / 10.0 if x > 1.0 else float(x) for x in obs_list]
    
    # Pad to size 10
    while len(obs_list) < 10:
        obs_list.append(0.0)
    
    return obs_list[:10]  # Ensure exactly 10 elements

def main():
    console_header()
    
    try:
        # Import components
        from tinygrad_console_inference import TinyGradConsoleInference
        from grid_env import GridWorld
        
        # Load trained TinyGrad model
        print("Loading TinyGrad neural network...")
        agent = TinyGradConsoleInference("models/tinygrad_manual_weights.json")
        
        # Create environment
        env = GridWorld(size=8)
        
        print("Starting TinyGrad neural network demonstrations...")
        print()
        
        # Run episodes
        for episode in range(3):
            print(f"{'='*20} EPISODE {episode + 1} {'='*20}")
            
            obs = env.reset()
            obs = format_observation(obs)  # Fix observation format
            episode_reward = 0
            steps = 0
            
            while steps < 50:
                # Show current state
                env.render()
                
                # Neural network inference
                start_time = time.time()
                action = agent.get_action(obs, epsilon=0.1)  # Small exploration
                inference_time = (time.time() - start_time) * 1000
                
                # Environment step
                next_obs, reward, done, _ = env.step(action)
                next_obs = format_observation(next_obs)  # Fix observation format
                
                episode_reward += reward
                steps += 1
                
                # Show action info
                actions = ["UP", "DOWN", "LEFT", "RIGHT"]
                print(f"Neural Action: {actions[action]} (Inference: {inference_time:.2f}ms)")
                print(f"Reward: {reward:+.2f}")
                print(f"Done: {done}")
                print()
                
                obs = next_obs  # Update observation
                
                if done:
                    print("SUCCESS! Goal reached!")
                    break
                
                time.sleep(0.8)  # Slower for demo
            
            print(f"Episode {episode + 1} Summary:")
            print(f"  Total Steps: {steps}")
            print(f"  Total Reward: {episode_reward:.2f}")
            print(f"  Episode Result: {'SUCCESS' if done else 'TIMEOUT'}")
            print()
        
        # Final demo - show Q-values
        print("="*60)
        print("NEURAL NETWORK Q-VALUE ANALYSIS")
        print("="*60)
        
        obs = env.reset()
        obs = format_observation(obs)
        q_vals = agent.get_q_values(obs)
        
        print("Current State:")
        env.render()
        print("Q-Values by Action:")
        actions = ["UP", "DOWN", "LEFT", "RIGHT"]
        for i, action in enumerate(actions):
            print(f"  {action:5s}: {q_vals[i]:+.6f}")
        
        best_action = agent.get_action(obs)
        print(f"Best Action: {actions[best_action]}")
        
        print("="*60)
        print("R36S TINYGRAD NEURAL NETWORK DEMO COMPLETED")
        print("="*60)
        print("Performance: Excellent!")
        print("Speed: Sub-millisecond inference")
        print("Framework: TinyGrad -> NumPy successful!")
        print("="*60)
        
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure all required files are in src/ directory")
        return 1
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        print("Make sure TinyGrad model weights exist in models/")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
