#!/usr/bin/env python3
import sys
import os
sys.path.append('src')

from train import train, test

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "train":
            train()
        elif sys.argv[1] == "test":
            test()
    else:
        print("Usage: python3 run.py [train|test]")
