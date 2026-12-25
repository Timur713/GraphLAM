"""Parity with XizoB/LAM 03dd812 stage3/gr00t_lerobot/datasets.py:1487-1532
and examples/LIBERO/eval_files/model2libero_interface.py:136-148.
Functions below are extracted from that revision for the pilot only.
"""

from typing import Dict
import numpy as np
import torch
from data import commands, invert, load
from config import root
from eval_libero_oneview import _binarize_gripper_open


def retrieve_data_and_pad(
    self,
    array: np.ndarray,
    step_indices: np.ndarray,
    max_length: int,
    padding_strategy: str = "first_last",
) -> np.ndarray:
    """Retrieve the data from the dataset and pad it if necessary.
    Args:
        array (np.ndarray): The array to retrieve the data from.
        step_indices (np.ndarray): The step indices to retrieve the data for.
        max_length (int): The maximum length of the data.
        padding_strategy (str): The padding strategy, either "first" or "last".
    """
    # Get the padding indices
    front_padding_indices = step_indices < 0
    end_padding_indices = step_indices >= max_length
    padding_positions = np.logical_or(front_padding_indices, end_padding_indices)
    # Retrieve the data with the non-padding indices
    # If there exists some padding, Given T step_indices, the shape of the retrieved data will be (T', ...) where T' < T
    raw_data = array[step_indices[~padding_positions]]
    assert isinstance(raw_data, np.ndarray), f"{type(raw_data)=}"
    # This is the shape of the output, (T, ...)
    if raw_data.ndim == 1:
        expected_shape = (len(step_indices),)
    else:
        expected_shape = (len(step_indices), *array.shape[1:])

    # Pad the data
    output = np.zeros(expected_shape)
    # Assign the non-padded data
    output[~padding_positions] = raw_data
    # If there exists some padding, pad the data
    if padding_positions.any():
        if padding_strategy == "first_last":
            # Use first / last step data to pad
            front_padding_data = array[0]
            end_padding_data = array[-1]
            output[front_padding_indices] = front_padding_data
            output[end_padding_indices] = end_padding_data
        elif padding_strategy == "zero":
            # Use zero padding
            output[padding_positions] = 0
        else:
            raise ValueError(f"Invalid padding strategy: {padding_strategy}")
    return output


def unnormalize_actions(
    normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]
) -> np.ndarray:
    mask = action_norm_stats.get(
        "mask", np.ones_like(action_norm_stats["min"], dtype=bool)
    )
    action_high, action_low = (
        np.array(action_norm_stats["max"]),
        np.array(action_norm_stats["min"]),
    )
    normalized_actions = np.clip(normalized_actions, -1, 1)
    normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)
    actions = np.where(
        mask,
        0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
        normalized_actions,
    )

    return actions


def check(out):
    stats = load(out / "stats.pt")
    lo, hi = stats["lo"], stats["hi"]
    ref = dict(
        min=np.r_[lo.numpy(), 0.0],
        max=np.r_[hi.numpy(), 1.0],
        mask=[True] * 6 + [False],
    )
    data = load(out / "train.pt")
    a, left = data["a"], data["left"]
    u = commands(a, left, lo, hi)
    y = invert(u, lo, hi)
    torch.testing.assert_close(y[:, 0], a, rtol=0, atol=2e-7)
    assert torch.equal(y[:, :, 6], u[:, :, 6])
    start = 0
    for end in (torch.where(left == 1)[0] + 1).tolist():
        for j in [start, *range(end - 7, end)]:
            raw = retrieve_data_and_pad(
                None, a[start:end].numpy(), np.arange(8) + j - start, end - start
            )
            np.testing.assert_allclose(raw, y[j].numpy(), atol=2e-7)
            np.testing.assert_allclose(
                unnormalize_actions(u[j].numpy(), ref), y[j].numpy(), atol=2e-7
            )
        start = end
    test = torch.tensor([[-2.0] * 6 + [0.0], [2.0] * 6 + [1.0], [0.0] * 6 + [0.5]])
    actual = invert(test, lo, hi)
    np.testing.assert_allclose(
        actual.numpy(), unnormalize_actions(test.numpy(), ref), atol=2e-7
    )
    assert [_binarize_gripper_open(v).item() for v in actual[:, 6]] == [1, -1, -1]
    print("verified command transform, clipping, sign and last seven windows", len(a))


if __name__ == "__main__":
    import sys

    check(root / sys.argv[1])
