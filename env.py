# env.py

from pathlib import Path
import yaml
from huggingface_hub import snapshot_download
import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from sim.simulator_factory import SimulatorFactory, init_channel

# global state to ensure we only start the simulator once per process
_SIM_STARTED = False
_SIM_INSTANCE = None


def _launch_simulator_once(publish_images=True, camera_port=5555, cameras=None):
    """
    create and start the simulator only once per python process.
    subsequent calls are no-ops and just return the same sim.
    """
    global _SIM_STARTED, _SIM_INSTANCE

    if _SIM_STARTED:
        return _SIM_INSTANCE

    # load config
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # override with defaults from make_env
    enable_offscreen = publish_images or config.get("ENABLE_OFFSCREEN", False)

    print("=" * 60)
    print("🤖 starting unitree g1 mujoco simulator")
    print("=" * 60)
    print(f"📁 scene: {config['ROBOT_SCENE']}")
    print(f"⏱️  timestep: {config['SIMULATE_DT']}s ({int(1 / config['SIMULATE_DT'])} hz)")
    print(f"👁️  visualization: {'ON' if config.get('ENABLE_ONSCREEN', True) else 'OFF'}")

    # configure cameras if requested
    camera_configs = {}
    if enable_offscreen:
        camera_list = cameras or ["head_camera"]
        for cam_name in camera_list:
            camera_configs[cam_name] = {"height": 480, "width": 640}
        print(f"📷 cameras: {', '.join(camera_list)} → zmq port {camera_port}")

    print("=" * 60)

    # init dds channel
    init_channel(config=config)

    # create simulator
    sim = SimulatorFactory.create_simulator(
        config=config,
        env_name="default",
        onscreen=config.get("ENABLE_ONSCREEN", True),
        offscreen=enable_offscreen,
        camera_configs=camera_configs,
    )

    # start simulator in a background thread so make_env can return
    # (if you really want blocking, set as_thread=False and don't return DummyEnv)
    print("\nsimulator running (background thread). press ctrl+c in main script to exit.")
    if enable_offscreen and publish_images:
        print(f"camera images publishing on tcp://localhost:{camera_port}")

    SimulatorFactory.start_simulator(
        sim,
        as_thread=True,
        enable_image_publish=publish_images,
        camera_port=camera_port,
    )

    _SIM_STARTED = True
    _SIM_INSTANCE = sim
    return sim


def make_env(
    n_envs=1,
    use_async_envs: bool = False,
    publish_images=True,
    camera_port=5555,
    cameras=None,
    **kwargs,
):
    """
    factory used by your runner:
        from env import make_env
        env = make_env()
    calling this multiple times in the same process will NOT start multiple sims.
    """

    # force defaults if you want
    publish_images = True
    camera_port = 5555
    cameras = None

    # ensure simulator is running (only once)
    _launch_simulator_once(
        publish_images=publish_images,
        camera_port=camera_port,
        cameras=cameras,
    )

    class DummyEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
            self.observation_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), 0.0, False, False, {}

        def run(self):
            # optional: expose sim control here later if you want
            pass

    return DummyEnv()
