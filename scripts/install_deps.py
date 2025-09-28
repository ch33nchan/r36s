#!/usr/bin/env python3
import os
import subprocess
import sys
import glob

def install_offline():
    deps_dir = "deps"
    if not os.path.exists(deps_dir):
        print("deps directory not found")
        return False
    
    wheel_files = glob.glob(os.path.join(deps_dir, "*.whl"))
    
    if not wheel_files:
        print("No wheel files found")
        return False
    
    print(f"Installing {len(wheel_files)} packages")
    
    success_count = 0
    for wheel_file in wheel_files:
        try:
            subprocess.run([
                "python3", "-m", "pip", "install", 
                "--no-deps", "--force-reinstall", wheel_file
            ], check=True, capture_output=True)
            success_count += 1
        except subprocess.CalledProcessError:
            print(f"Failed: {os.path.basename(wheel_file)}")
    
    print(f"Installed {success_count}/{len(wheel_files)} packages")
    return success_count > 0

def test_imports():
    test_packages = ["numpy", "gym", "matplotlib"]
    for pkg in test_packages:
        try:
            __import__(pkg)
            print(f"{pkg} available")
        except ImportError:
            print(f"{pkg} not available")

if __name__ == "__main__":
    install_offline()
    test_imports()
