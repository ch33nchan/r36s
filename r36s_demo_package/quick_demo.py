"""
Quick R36S Demo - Test the system before full showcase
"""

import sys
import os

# Add current directory to path
sys.path.append('src')
sys.path.append('.')

def quick_test():
    print("="*50)
    print("R36S QUICK SYSTEM TEST")
    print("="*50)
    
    try:
        # Test TinyGrad
        print("Testing TinyGrad...")
        from tinygrad import Tensor
        from tinygrad.nn import Linear
        
        layer = Linear(4, 8)
        x = Tensor([1, 2, 3, 4])
        out = layer(x)
        print(f"✅ TinyGrad working: {out.shape}")
        
        # Test comprehensive environments
        print("Testing game environments...")
        from comprehensive_game_environments import make_environment
        
        env = make_environment('snake', grid_size=6)
        obs, _ = env.reset()
        print(f"✅ Snake environment: {obs.shape}")
        
        env = make_environment('cartpole')
        obs, _ = env.reset()
        print(f"✅ CartPole environment: {obs.shape}")
        
        # Test working system
        print("Testing complete system...")
        from complete_working_system import CompletePufferLibSystem
        
        system = CompletePufferLibSystem("CartPole-v1", num_envs=4)
        print("✅ PufferLib + TinyGrad system created")
        
        # Quick training test
        print("Quick training test...")
        exp_results = system.collect_experience(num_steps=200)
        print(f"✅ Experience collection: {exp_results['steps_collected']} steps")
        
        train_results = system.train_network(num_iterations=10)
        print(f"✅ Training: {train_results['training_steps']} steps")
        
        print("\n🎮 ALL SYSTEMS READY FOR R36S! 🎮")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = quick_test()
    if success:
        print("\nReady to run full R36S showcase!")
    else:
        print("\nFix issues before running showcase")
