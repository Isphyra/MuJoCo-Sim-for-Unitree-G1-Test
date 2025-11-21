# env.py


from pathlib import Path
import yaml
from huggingface_hub import snapshot_download
import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
snapshot_download(repo_id='lerobot/unitree-g1-mujoco', revision=None, cache_dir=None)

from sim.simulator_factory import SimulatorFactory, init_channel

print("Env initialized")