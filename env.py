
from pathlib import Path
import subprocess
import sys
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from huggingface_hub import snapshot_download
snapshot_download(repo_id='lerobot/unitree-g1-mujoco', revision=None, cache_dir=None)

def make_env(
    n_envs=1,
    use_async_envs: bool = False,
    publish_images=True,
    camera_port=5555,
    cameras=None,
    **kwargs,
):
    """
    just launch run_sim.py as a subprocess (non-blocking)
    then return a dummy gym env.
    """

    # path to this repo's run_sim.py
    repo_dir = Path(__file__).parent
    run_sim = repo_dir / "run_sim.py"

    print("=" * 60)
    print("launching run_sim.py as subprocess")
    print("path:", run_sim)
    print("=" * 60)

    # subprocess: completely independent simulator
    proc = subprocess.Popen(
        [sys.executable, str(run_sim)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    print(f"simulator started as pid={proc.pid}")

    # minimal env for envhub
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
            if self.process.poll() is None:
                print("terminating simulator subprocess...")
                self.process.terminate()

        def run(self):
            pass

    return DummyEnv(proc)
