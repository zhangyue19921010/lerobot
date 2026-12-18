#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import math
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch

from lerobot.configs import FrameSelectionConfig
from lerobot.utils.constants import ACTION

from .feature_utils import get_delta_indices
from .storage import DEFAULT_STORAGE_FORMAT

if TYPE_CHECKING:
    from .lerobot_dataset import LeRobotDataset

logger = logging.getLogger(__name__)


def _action_anchors(selected: np.ndarray, offsets: list[int]) -> np.ndarray:
    """Keep selected anchors with at least one real action and no unselected real actions."""
    valid = selected.copy()
    has_action = np.zeros_like(selected)
    for offset in offsets:
        # Only the overlap is real. Beyond the episode the reader pads the action.
        start, stop = max(0, -offset), min(len(selected), len(selected) - offset)
        if start < stop:
            valid[start:stop] &= selected[start + offset : stop + offset]
            has_action[start:stop] = True
    return valid & has_action


def resolve_frame_masks(
    dataset: "LeRobotDataset",
    selection: FrameSelectionConfig,
    rename_map: dict[str, str],
    action_target_delta_indices: list[int] | None = None,
) -> dict[int, np.ndarray]:
    """Build episode-local masks. By default all actions read by the dataset are training targets."""
    starts = np.asarray(dataset.meta.episodes["dataset_from_index"])
    lengths = np.asarray(dataset.meta.episodes["dataset_to_index"]) - starts
    ranges: dict[int, list[tuple[int, int]]] = {}
    for episode, start, stop in selection.ranges or []:
        if episode >= len(lengths) or stop > lengths[episode]:
            raise ValueError(f"frame_selection range {(episode, start, stop)} is outside the dataset.")
        ranges.setdefault(episode, []).append((start, stop))

    interventions = None
    if selection.intervention_only:
        if dataset.meta.storage_format != DEFAULT_STORAGE_FORMAT:
            raise ValueError("intervention_only requires the default LeRobot Parquet storage format.")
        table = dataset.hf_dataset.data
        if "intervention" not in table.column_names:
            raise ValueError("intervention_only requires an 'intervention' column.")
        interventions = table.column("intervention").to_numpy()
        if interventions.dtype != np.bool_:
            raise ValueError("The 'intervention' column must contain non-null boolean values.")

    offsets = None
    if selection.mode == "actions":
        action_key = next((key for key in dataset.features if rename_map.get(key, key) == ACTION), None)
        if action_key is None:
            raise ValueError("frame_selection.mode='actions' requires an action feature.")
        offsets = action_target_delta_indices
        if offsets is None:
            offsets = get_delta_indices(dataset.delta_timestamps or {}, dataset.fps).get(action_key, [0])

    masks = {}
    mapping = dataset.absolute_to_relative_idx
    for episode in dataset.episodes if dataset.episodes is not None else range(len(starts)):
        if ranges and episode not in ranges:
            continue
        length = lengths[episode]
        selected = np.full(length, not ranges, dtype=bool)
        for start, stop in ranges.get(episode, []):
            selected[start:stop] = True
        if interventions is not None:
            first = int(starts[episode])
            if mapping is not None:
                first = mapping[first]
            selected &= interventions[first : first + length]
        masks[episode] = _action_anchors(selected, offsets) if offsets is not None else selected
    return masks


class EpisodeAwareSampler:
    """Sampler over episode frames that stores only contiguous run boundaries.

    Logical positions map to frame indices on the fly (one run per episode by default)
    instead of materializing a Python list of every frame index.

    Each epoch is shuffled with a `torch.randperm` seeded from `(seed, epoch)`, so the data order
    is a pure function of `(seed, epoch)`: it reproduces on every rank without synchronizing the
    global RNG (no `generator` to sync across distributed ranks), and `state_dict` /
    `load_state_dict` resume a run sample-exactly by regenerating the epoch's permutation and
    continuing from the saved offset. Each call to `__iter__` advances the epoch. During a
    resumed epoch, `__len__` still reports the full length.

    Epoch advancement: `__iter__` eagerly advances the epoch, and `set_epoch` / `load_state_dict`
    set it explicitly. Within a single run callers should rely on exactly one of these mechanisms,
    not both: advancing the epoch by hand *and* letting `__iter__` auto-advance over the same
    iterations would skip or repeat epochs. The training loop drives it purely through `__iter__`
    (via `cycle`); `set_epoch` / `load_state_dict` are used only to (re)position before iteration
    starts (e.g. on resume or in tests).
    """

    def __init__(
        self,
        dataset_from_indices: list[int],
        dataset_to_indices: list[int],
        episode_indices_to_use: list | None = None,
        drop_n_first_frames: int = 0,
        drop_n_last_frames: int = 0,
        shuffle: bool = False,
        seed: int = 0,
        absolute_to_relative_idx: Mapping[int, int] | None = None,
        frame_masks: Mapping[int, np.ndarray] | None = None,
    ):
        """
        Args:
            dataset_from_indices: Start index of each episode in the dataset.
            dataset_to_indices: End index of each episode in the dataset.
            episode_indices_to_use: Episode indices to use; None means all.
            drop_n_first_frames: Frames to drop from the start of each episode.
            drop_n_last_frames: Frames to drop from the end of each episode.
            shuffle: Whether to shuffle the indices.
            seed: Seed the permutation is derived from (together with the epoch).
            frame_masks: Boolean masks of allowed anchors by original episode index.
                When provided, episodes absent from the mapping are skipped.
        """
        if drop_n_first_frames < 0:
            raise ValueError(f"drop_n_first_frames must be >= 0, got {drop_n_first_frames}")
        if drop_n_last_frames < 0:
            raise ValueError(f"drop_n_last_frames must be >= 0, got {drop_n_last_frames}")

        from_indices = np.asarray(dataset_from_indices, dtype=np.int64)
        to_indices = np.asarray(dataset_to_indices, dtype=np.int64)
        if from_indices.shape != to_indices.shape:
            raise ValueError(
                f"dataset_from_indices and dataset_to_indices must have the same length, "
                f"got {len(from_indices)} and {len(to_indices)}"
            )

        used: np.ndarray = np.ones(len(from_indices), dtype=bool)
        if episode_indices_to_use is not None:
            used = np.zeros(len(from_indices), dtype=bool)
            used[np.asarray(episode_indices_to_use, dtype=np.int64)] = True

        starts = from_indices + drop_n_first_frames
        lengths = to_indices - drop_n_last_frames - starts
        for episode_idx in np.flatnonzero(used & (lengths <= 0)):
            logger.warning(
                "Episode %d has %d frames but drop_n_first_frames=%d and "
                "drop_n_last_frames=%d removes all frames. Skipping.",
                episode_idx,
                to_indices[episode_idx] - from_indices[episode_idx],
                drop_n_first_frames,
                drop_n_last_frames,
            )
        used &= lengths > 0
        if not used.any():
            raise ValueError(
                "No valid frames remain after applying drop_n_first_frames and drop_n_last_frames. "
                "All episodes were either filtered out or had too few frames."
            )

        if frame_masks is None:
            self._starts = starts[used]
            self._cum_lengths = np.cumsum(lengths[used])
        else:
            runs = []
            for episode in np.flatnonzero(used):
                if episode not in frame_masks:
                    continue
                mask = frame_masks[episode]
                if mask.dtype != np.bool_ or mask.shape != (to_indices[episode] - from_indices[episode],):
                    raise ValueError(f"Expected a boolean mask matching the length of episode {episode}.")
                # Trim only the original episode boundaries, never each selected run.
                mask = mask[drop_n_first_frames : drop_n_first_frames + lengths[episode]]
                edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
                if edges.size:
                    runs.append(edges.reshape(-1, 2) + starts[episode])
            if not runs:
                raise ValueError("No valid training samples remain after frame selection.")
            self._starts, stops = np.concatenate(runs).T
            self._cum_lengths = np.cumsum(stops - self._starts)
        self._num_frames = int(self._cum_lengths[-1])
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0
        self._start_index = 0
        self._absolute_to_relative = absolute_to_relative_idx

    @property
    def indices(self) -> list[int]:
        """Materialized frame indices in unshuffled order; O(num_frames), introspection only."""
        return [self._frame_index(k) for k in range(self._num_frames)]

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def state_dict(self) -> dict:
        return {"epoch": self._epoch, "start_index": self._start_index}

    def load_state_dict(self, state: dict) -> None:
        self._epoch = state["epoch"]
        self._start_index = state["start_index"]

    def _epoch_generator(self, epoch: int) -> torch.Generator:
        # Derive a per-epoch seed from (seed, epoch) so the permutation is a pure function of both
        # and reproduces identically on every rank without touching the global RNG.
        epoch_seed = int(np.random.SeedSequence([self.seed, epoch]).generate_state(1, dtype=np.uint64)[0])
        return torch.Generator().manual_seed(epoch_seed)

    def _frame_index(self, position: int) -> int:
        episode = int(np.searchsorted(self._cum_lengths, position, side="right"))
        position_in_episode = position - (int(self._cum_lengths[episode - 1]) if episode > 0 else 0)
        absolute_idx = int(self._starts[episode]) + position_in_episode
        if self._absolute_to_relative is not None:
            return self._absolute_to_relative[absolute_idx]
        return absolute_idx

    def __iter__(self) -> Iterator[int]:
        # Advance epoch state eagerly, not on first consumption of the generator.
        epoch, start = self._epoch, self._start_index
        self._epoch += 1
        self._start_index = 0
        return self._iter_epoch(epoch, start)

    def _iter_epoch(self, epoch: int, start: int) -> Iterator[int]:
        if self.shuffle:
            order = torch.randperm(self._num_frames, generator=self._epoch_generator(epoch))
            for k in range(start, self._num_frames):
                yield self._frame_index(int(order[k]))
        else:
            for k in range(start, self._num_frames):
                yield self._frame_index(k)

    def __len__(self) -> int:
        return self._num_frames


def compute_sampler_state(step: int, num_frames: int, batch_size: int, num_processes: int) -> dict:
    """Map an optimization step to an `EpisodeAwareSampler` state for sample-exact resume.

    Under accelerate's batch sharding, one step consumes `batch_size * num_processes` sampler
    positions and each rank sees `ceil(ceil(num_frames / batch_size) / num_processes)` batches
    per epoch (`even_batches` padding included). The start index provably stays below
    `num_frames`; the `min` is defensive.

    Assumptions (resume is only sample-exact when they hold):
        - `num_processes` and `batch_size` match the run that wrote the checkpoint. Both scale how
          many positions a step consumes, so the epoch/offset are wrong if either changed. The
          caller passes the checkpoint's `num_processes` and `batch_size` and warns on a mismatch.
        - accelerate uses `even_batches=True` (its default). The `ceil(... / num_processes)` term
          mirrors that padding; with `even_batches=False` the per-epoch batch count differs and
          the boundary is off.
    """
    batches_per_epoch = math.ceil(math.ceil(num_frames / batch_size) / num_processes)
    epoch, batches_into_epoch = divmod(step, batches_per_epoch)
    start_index = min(batches_into_epoch * batch_size * num_processes, num_frames)
    return {"epoch": epoch, "start_index": start_index}
