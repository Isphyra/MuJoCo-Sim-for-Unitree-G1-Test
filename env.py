from pathlib import Path
import subprocess
import sys
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from huggingface_hub import snapshot_download
import os
import signal
snapshot_download("lerobot/unitree-g1-mujoco")


def make_env(n_envs=1, use_async_envs=False, **kwargs):

    # define run_sim FIRST
    repo_dir = Path(__file__).parent
    run_sim = repo_dir / "run_sim.py"

    print("=" * 60)
    print("launching run_sim.py as subprocess")
    print("path:", run_sim)
    print("=" * 60)

    # now you can launch it
    proc = subprocess.Popen([sys.executable, str(run_sim)])
    print(f"simulator started as pid={proc.pid}")

    class DummyEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self, process):
            super().__init__()
            self.process = process
            self.action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
            self.observation_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

        def reset(self, seed=None, options=None):
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), 0.0, False, False, {}

        def close(self):
            pass


        def kill_sim(self):
            """manually kill the simulator process group (parent + children)."""
            if self.process is None:
                return
    
            try:
                pgid = os.getpgid(self.process.pid)
            except ProcessLookupError:
                # process already gone
                return
    
            print(f"killing simulator process group pgid={pgid} (pid={self.process.pid})...")
            # send SIGTERM to the whole group
            os.killpg(pgid, signal.SIGTERM)
    
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                print("force killing simulator process group...")
                os.killpg(pgid, signal.SIGKILL)
    
            self.process = None

    return DummyEnv(proc)
