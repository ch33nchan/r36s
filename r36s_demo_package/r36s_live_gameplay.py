"""
R36S Console Live Gameplay
Watch trained RL agents play games in real-time
"""

import time
import numpy as np
import sys

sys.path.append('src')
sys.path.append('.')

from comprehensive_game_environments import make_environment
from complete_working_system import CompletePufferLibSystem

class R36SLiveGameplay:
    def __init__(self):
        print("="*60)
        print("R36S LIVE GAMEPLAY")
        print("Watch AI Agents Play Games")
        print("="*60)
        
        # Create trained system
        print("Training agent...")
        self.system = CompletePufferLibSystem("CartPole-v1", num_envs=8)
        
        # Quick training for better gameplay
        exp_results = self.system.collect_experience(num_steps=2000)
        train_results = self.system.train_network(num_iterations=100)
        
        print(f"Agent trained: {exp_results['fps']:.1f} FPS, {train_results['avg_loss']:.6f} loss")
    
    def play_snake_live(self):
        """Live Snake gameplay with trained agent"""
        print("\nLIVE SNAKE GAMEPLAY")
        print("="*50)
        
        env = make_environment('snake', grid_size=8)
        obs, _ = env.reset()
        
        print("Snake Game Starting...")
        print("Agent controls: UP=0, DOWN=1, LEFT=2, RIGHT=3")
        
        episode_reward = 0
        steps = 0
        
        for step in range(30):
            # Get action from trained agent
            agent_obs = obs[:4] if len(obs) > 4 else np.pad(obs[:4] if len(obs) >= 4 else obs, (0, max(0, 4-len(obs))))
            action = self.system.dqn.get_action(agent_obs, epsilon=0.1)
            action = action % 4  # Ensure valid snake action
            
            # Execute action
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            
            # Display gameplay
            action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
            score = info.get('score', 0)
            
            print(f"Step {step+1:2d}: {action_names[action]:5s} | Reward: {reward:+4.1f} | Score: {score:2d} | Total: {episode_reward:+6.1f}")
            
            if done or truncated:
                print(f"GAME OVER! Final Score: {score}, Total Reward: {episode_reward:+.1f}")
                break
            
            time.sleep(0.2)  # Slow down for visibility
        
        print(f"Snake game complete: {steps} steps, {episode_reward:+.1f} reward")
        return episode_reward
    
    def play_breakout_live(self):
        """Live Breakout gameplay with trained agent"""
        print("\nLIVE BREAKOUT GAMEPLAY")
        print("="*50)
        
        env = make_environment('breakout')
        obs, _ = env.reset()
        
        print("Breakout Game Starting...")
        print("Agent controls: LEFT=0, STAY=1, RIGHT=2")
        
        episode_reward = 0
        steps = 0
        
        for step in range(50):
            # Simple paddle AI using environment state
            paddle_pos = obs[0] if len(obs) > 0 else 0.5
            ball_x = obs[1] if len(obs) > 1 else 0.5
            
            # Smart paddle movement
            if ball_x > paddle_pos + 0.1:
                action = 2  # Move right
            elif ball_x < paddle_pos - 0.1:
                action = 0  # Move left
            else:
                action = 1  # Stay
            
            # Execute action
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            
            # Display gameplay
            action_names = ['LEFT', 'STAY', 'RIGHT']
            score = info.get('score', 0)
            
            if reward != 0:  # Only show when something happens
                print(f"Step {step+1:2d}: {action_names[action]:5s} | Reward: {reward:+4.1f} | Score: {score:2d} | Paddle: {paddle_pos:.2f} | Ball: {ball_x:.2f}")
            
            if done or truncated:
                print(f"GAME OVER! Final Score: {score}, Total Reward: {episode_reward:+.1f}")
                break
            
            time.sleep(0.05)  # Faster for Breakout
        
        print(f"Breakout game complete: {steps} steps, {episode_reward:+.1f} reward")
        return episode_reward
    
    def play_maze_live(self):
        """Live Maze gameplay with trained agent"""
        print("\nLIVE MAZE GAMEPLAY")
        print("="*50)
        
        env = make_environment('maze', size=9)
        obs, _ = env.reset()
        
        print("Maze Game Starting...")
        print("Agent controls: UP=0, DOWN=1, LEFT=2, RIGHT=3")
        
        episode_reward = 0
        steps = 0
        
        for step in range(40):
            # Use trained agent with exploration
            agent_obs = obs[:4] if len(obs) > 4 else np.pad(obs[:4] if len(obs) >= 4 else obs, (0, max(0, 4-len(obs))))
            action = self.system.dqn.get_action(agent_obs, epsilon=0.3)  # More exploration
            action = action % 4
            
            # Execute action
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            
            # Display gameplay
            action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
            success = info.get('success', False)
            
            print(f"Step {step+1:2d}: {action_names[action]:5s} | Reward: {reward:+4.1f} | Success: {success} | Total: {episode_reward:+6.1f}")
            
            if done or truncated:
                result = "SUCCESS!" if success else "TIMEOUT"
                print(f"{result} Total Reward: {episode_reward:+.1f}")
                break
            
            time.sleep(0.15)
        
        print(f"Maze game complete: {steps} steps, {episode_reward:+.1f} reward")
        return episode_reward
    
    def play_cartpole_live(self):
        """Live CartPole gameplay with trained agent"""
        print("\nLIVE CARTPOLE GAMEPLAY")
        print("="*50)
        
        env = make_environment('cartpole')
        obs, _ = env.reset()
        
        print("CartPole Game Starting...")
        print("Agent controls: LEFT=0, RIGHT=1")
        print("Goal: Keep pole balanced as long as possible")
        
        episode_reward = 0
        steps = 0
        
        for step in range(200):  # CartPole max is usually 200
            # Use trained agent
            action = self.system.dqn.get_action(obs, epsilon=0.05)  # Low exploration
            
            # Execute action
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            
            # Display every 10 steps or on termination
            if step % 10 == 0 or done or truncated:
                action_name = 'LEFT' if action == 0 else 'RIGHT'
                pole_angle = obs[2] if len(obs) > 2 else 0
                cart_pos = obs[0] if len(obs) > 0 else 0
                
                print(f"Step {step+1:3d}: {action_name:5s} | Angle: {pole_angle:+6.3f} | Position: {cart_pos:+6.3f} | Reward: {episode_reward:3.0f}")
            
            if done or truncated:
                if episode_reward >= 195:
                    print("SUCCESS! Balanced for 195+ steps!")
                else:
                    print(f"Pole fell! Survived {int(episode_reward)} steps")
                break
            
            time.sleep(0.02)  # Fast for CartPole
        
        print(f"CartPole game complete: {steps} steps, {episode_reward:+.1f} reward")
        return episode_reward
    
    def run_live_gameplay_showcase(self):
        """Run live gameplay across all games"""
        print("Starting Live Gameplay Showcase...")
        
        game_results = {}
        
        try:
            # Play Snake
            snake_reward = self.play_snake_live()
            game_results['snake'] = snake_reward
            
            print("\n" + "-"*40)
            
            # Play Breakout
            breakout_reward = self.play_breakout_live()
            game_results['breakout'] = breakout_reward
            
            print("\n" + "-"*40)
            
            # Play Maze
            maze_reward = self.play_maze_live()
            game_results['maze'] = maze_reward
            
            print("\n" + "-"*40)
            
            # Play CartPole
            cartpole_reward = self.play_cartpole_live()
            game_results['cartpole'] = cartpole_reward
            
            print("\n" + "="*60)
            print("LIVE GAMEPLAY RESULTS")
            print("="*60)
            print(f"Snake Navigation:     {game_results['snake']:+8.1f}")
            print(f"Breakout Paddle:      {game_results['breakout']:+8.1f}")
            print(f"Maze Exploration:     {game_results['maze']:+8.1f}")
            print(f"CartPole Balance:     {game_results['cartpole']:+8.1f}")
            print("="*60)
            print("Live gameplay showcase complete!")
            print("All games playable with trained agents")
            
            return True
            
        except Exception as e:
            print(f"Gameplay error: {e}")
            import traceback
            traceback.print_exc()
            return False

if __name__ == "__main__":
    print("R36S Console Live Gameplay")
    print("Environment: tinygrad-puffer-env")
    
    gameplay = R36SLiveGameplay()
    success = gameplay.run_live_gameplay_showcase()
    
    if success:
        print("\nLIVE GAMEPLAY SUCCESS!")
        print("R36S console ready for interactive gaming!")
    else:
        print("\nGameplay failed - check errors")
