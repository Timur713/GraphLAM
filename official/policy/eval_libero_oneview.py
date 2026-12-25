"""Local policy adapter of XizoB/LAM 03dd812 examples/LIBERO/eval_files/eval_libero_oneview.py.
No RPC or wrist rendering. Query the agentview camera only when requesting a chunk.
"""

import pathlib
import random

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
        "use_camera_obs": False,
        "hard_reset": True,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(
        seed
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


horizon = {"spatial": 220, "goal": 300, "object": 280, "10": 520}


def create(suite, idx, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tasks = benchmark.get_benchmark_dict()["libero_" + suite]()
    env, lang = _get_libero_env(tasks.get_task(idx), LIBERO_ENV_RESOLUTION, seed)
    return env, lang, tasks.get_task_init_states(idx)


def reset(env, state, seed):
    env.seed(seed)
    env.reset()
    if state is not None:
        env.set_init_state(state)
    for _ in range(10):
        env.step(LIBERO_DUMMY_ACTION)


def render(env):
    rgb = env.env.sim.render(
        camera_name="agentview", width=256, height=256, depth=False
    )
    return np.ascontiguousarray(rgb[::-1, ::-1])


def advance(env, actions):
    for i, action in enumerate(actions, 1):
        command = np.concatenate([action[:6], _binarize_gripper_open(action[6])])
        _, _, done, _ = env.step(command.tolist())
        if done:
            break
    return i, bool(done)


if __name__ == "__main__":
    import time

    from features import decode, episodes

    env, lang, states = create("spatial", 0)
    d, f = next(e[4:] for e in episodes() if e[2] == lang)
    ref = decode(d, f)[0].numpy().astype(float)
    for s in [None, states[0]]:
        reset(env, s, 5723)
        print("MAE", np.abs(ref - render(env)).mean())
        t = time.monotonic()
        for j in range(10):
            im = render(env)
            advance(env, np.tile([0.0] * 6 + [1.0], (8, 1)))
        print("fps", 80 / (time.monotonic() - t))
    env.close()
