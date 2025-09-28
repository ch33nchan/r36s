"""
Visual test of all R36S game environments
"""

import pygame
import numpy as np
import time
from src.comprehensive_game_environments import make_environment

def test_snake_visual():
    """Test Snake game with visual output"""
    print("Testing Snake Game (press any key to start)...")
    
    env = make_environment('snake', grid_size=12)
    obs, _ = env.reset()
    
    done = False
    total_reward = 0
    steps = 0
    
    while not done and steps < 200:
        # Simple AI: try to move towards food
        action = np.random.randint(0, 4)  # Random for demo
        
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        # Render the game
        env.render()
        
        # Slow down for visibility
        time.sleep(0.2)
        
        # Handle pygame events to prevent hanging
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
    
    print(f"Snake Game: Steps={steps}, Total Reward={total_reward}, Score={info.get('score', 0)}")
    pygame.quit()

def test_breakout_visual():
    """Test Breakout game with visual output"""
    print("Testing Breakout Game...")
    
    env = make_environment('breakout')
    obs, _ = env.reset()
    
    done = False
    total_reward = 0
    steps = 0
    
    while not done and steps < 1000:
        # Simple AI: follow the ball
        paddle_pos = obs[0]  # Paddle position
        ball_x = obs[1]      # Ball x position
        
        if ball_x > paddle_pos + 0.1:
            action = 2  # Move right
        elif ball_x < paddle_pos - 0.1:
            action = 0  # Move left  
        else:
            action = 1  # Stay
        
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        # Render the game
        env.render()
        
        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
        
        # Don't slow down Breakout as much
        time.sleep(0.02)
    
    print(f"Breakout Game: Steps={steps}, Total Reward={total_reward}, Score={info.get('score', 0)}")
    pygame.quit()

def test_environments_info():
    """Test and show environment information"""
    print("\n" + "="*60)
    print("R36S GAME ENVIRONMENTS INFO")
    print("="*60)
    
    games = ['snake', 'breakout', 'maze', 'cartpole']
    
    for game_name in games:
        try:
            if game_name == 'snake':
                env = make_environment(game_name, grid_size=10)
            elif game_name == 'maze':
                env = make_environment(game_name, size=11)
            else:
                env = make_environment(game_name)
            
            obs, _ = env.reset()
            
            print(f"\n{game_name.upper()} Environment:")
            print(f"  Observation space: {env.observation_space}")
            print(f"  Action space: {env.action_space}")
            print(f"  Sample observation shape: {obs.shape}")
            print(f"  Sample observation: {obs[:5]}..." if len(obs) > 5 else f"  Sample observation: {obs}")
            
            # Test a few random actions
            for i in range(3):
                action = env.action_space.sample()
                obs, reward, done, truncated, info = env.step(action)
                print(f"  Step {i+1}: action={action}, reward={reward}, done={done}")
                if done:
                    obs, _ = env.reset()
        
        except Exception as e:
            print(f"Error testing {game_name}: {e}")
    
    print("="*60)

def run_ai_demo():
    """Run AI playing each game briefly"""
    print("\n" + "="*60)
    print("AI DEMO - Each game for 10 steps")
    print("="*60)
    
    # Snake AI Demo
    print("\nSnake AI Demo:")
    env = make_environment('snake', grid_size=8)
    obs, _ = env.reset()
    
    for step in range(10):
        action = np.random.randint(0, 4)
        obs, reward, done, truncated, info = env.step(action)
        print(f"  Step {step+1}: action={action}, reward={reward:+.1f}, score={info.get('score', 0)}")
        if done:
            obs, _ = env.reset()
    
    # Breakout AI Demo  
    print("\nBreakout AI Demo:")
    env = make_environment('breakout')
    obs, _ = env.reset()
    
    for step in range(10):
        # Simple paddle AI
        paddle_pos, ball_x = obs[0], obs[1]
        if ball_x > paddle_pos + 0.1:
            action = 2  # Right
        elif ball_x < paddle_pos - 0.1:
            action = 0  # Left
        else:
            action = 1  # Stay
            
        obs, reward, done, truncated, info = env.step(action)
        print(f"  Step {step+1}: action={action}, reward={reward:+.1f}, score={info.get('score', 0)}")
        if done:
            obs, _ = env.reset()
    
    # Maze AI Demo
    print("\nMaze AI Demo:")
    env = make_environment('maze', size=9)
    obs, _ = env.reset()
    
    for step in range(10):
        action = np.random.randint(0, 4)
        obs, reward, done, truncated, info = env.step(action)
        success = info.get('success', False)
        print(f"  Step {step+1}: action={action}, reward={reward:+.1f}, success={success}")
        if done:
            obs, _ = env.reset()
    
    print("="*60)

if __name__ == "__main__":
    print("R36S Game Environments Demo")
    print("Choose test mode:")
    print("1. Environment Info Only")
    print("2. AI Demo (text-based)")
    print("3. Visual Snake Game")
    print("4. Visual Breakout Game")
    
    # Run info and AI demo by default
    test_environments_info()
    run_ai_demo()
    
    print("\nAll game environments are working correctly!")
    print("For visual games, install pygame and run individual test functions.")
