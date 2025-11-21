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


class UnitreeG1SimulationEnvironment:
    """
    Unitree G1 Simulation Environment for EnvHub.
    """
    def __init__(self, config_path=None):
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"

        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # init DDS/communication
        init_channel(config=self.config)

        # create simulator (initially without cameras to avoid OpenGL conflicts)
        self.sim = SimulatorFactory.create_simulator(
            config=self.config,
            env_name="default",
            onscreen=False,  # Will be enabled later if needed without cameras
            offscreen=False,
            camera_configs={},   # populated by run() or make_env() if needed
        )

    def run(self, publish_images=False, camera_port=5555, cameras=None):
        """
        Launches the simulator exactly like run_sim.py
        """
        config = self.config

        # configure cameras for offscreen rendering
        camera_configs = {}
        enable_offscreen = publish_images or config.get("ENABLE_OFFSCREEN", False)

        if enable_offscreen:
            camera_list = cameras or ["head_camera"]
            for cam_name in camera_list:
                camera_configs[cam_name] = {"height": 480, "width": 640}

        # re-create simulator with correct camera config
        self.sim = SimulatorFactory.create_simulator(
            config=config,
            env_name="default",
            onscreen=config.get("ENABLE_ONSCREEN", True),
            offscreen=enable_offscreen,
            camera_configs=camera_configs,
        )

        print("Starting Unitree G1 Simulator ...")

        try:
            SimulatorFactory.start_simulator(
                self.sim,
                as_thread=False,
                enable_image_publish=publish_images,
                camera_port=camera_port,
            )
        except KeyboardInterrupt:
            print("\nShutting down simulator...")
            self.sim.close()

    # optional cleanup
    def close(self):
        self.sim.close()
        
def make_env(n_envs=1, use_async_envs: bool = False, 
             publish_images=False, camera_port=5555, cameras=None, **kwargs):
    """
    Required entrypoint for EnvHub.
    Returns an environment instance with running simulator.
    """
    # Fix module path for multiprocessing subprocess
    import sys
    import os
    from pathlib import Path
    
    # Add Hub directory to PYTHONPATH so subprocess can find 'sim' module
    hub_dir = str(Path(__file__).parent)
    if hub_dir not in sys.path:
        sys.path.insert(0, hub_dir)
    
    # Also set PYTHONPATH environment variable for spawned subprocess
    if 'PYTHONPATH' in os.environ:
        if hub_dir not in os.environ['PYTHONPATH']:
            os.environ['PYTHONPATH'] = f"{hub_dir}:{os.environ['PYTHONPATH']}"
    else:
        os.environ['PYTHONPATH'] = hub_dir
    # Create the simulation environment
    sim_env = UnitreeG1SimulationEnvironment(**kwargs)
    
    # Configure cameras if publishing is enabled
    camera_configs = {}
    enable_offscreen = False
    if publish_images:
        camera_list = cameras or ["head_camera"]
        for cam_name in camera_list:
            camera_configs[cam_name] = {"height": 480, "width": 640}
        enable_offscreen = True
    
    # Recreate simulator with camera configs if needed
    if publish_images:
        # Try to enable both onscreen and offscreen rendering
        # Note: This may cause OpenGL conflicts on some systems
        sim_env.sim = SimulatorFactory.create_simulator(
            config=sim_env.config,
            env_name="default",
            onscreen=sim_env.config.get("ENABLE_ONSCREEN", True),
            offscreen=enable_offscreen,
            camera_configs=camera_configs,
        )
    
    # Start simulator in background thread so it renders
    import threading
    
    def run_simulator():
        try:
            print("Starting Unitree G1 Simulator in background thread...")
            SimulatorFactory.start_simulator(
                sim_env.sim,
                as_thread=False,
                enable_image_publish=publish_images,  # ← Use the parameter
                camera_port=camera_port,
            )
        except Exception as e:
            print(f"Simulator thread error: {e}")
    
    sim_thread = threading.Thread(target=run_simulator, daemon=True)
    sim_thread.start()
    
    # Give thread time to start up
    import time
    time.sleep(0.5)
    
    class DummyEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.sim_env = sim_env
            self.sim_thread = sim_thread
            self.action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
            self.observation_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), 0.0, False, False, {}
        
        def close(self):
            self.sim_env.close()

    return DummyEnv()