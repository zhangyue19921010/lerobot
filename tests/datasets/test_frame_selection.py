#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from types import SimpleNamespace

import draccus
import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from datasets import Dataset

from lerobot.common.train_utils import save_training_metadata
from lerobot.configs import DatasetConfig, FrameSelectionConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import (
    EpisodeAwareSampler,
    LeRobotDataset,
    make_train_eval_datasets,
    resolve_frame_masks,
)
from lerobot.policies import DiffusionConfig, Flux3Config
from lerobot.scripts.lerobot_train import make_dataloaders
from lerobot.utils.constants import TRAINING_STATE_DIR

pytestmark = pytest.mark.dataset


def test_frame_selection_cli_and_checkpoint(tmp_path):
    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            "--dataset.repo_id=test/data",
            "--dataset.frame_selection.ranges=[[3,8,14],[5,1,9]]",
            "--dataset.frame_selection.intervention_only=true",
            "--dataset.frame_selection.mode=anchor",
            "--policy.type=act",
            "--policy.device=cpu",
        ],
    )
    assert cfg.dataset.frame_selection == FrameSelectionConfig(
        ranges=[(3, 8, 14), (5, 1, 9)], intervention_only=True, mode="anchor"
    )
    cfg.save_pretrained(tmp_path)
    assert (
        TrainPipelineConfig.from_pretrained(tmp_path).dataset.frame_selection == cfg.dataset.frame_selection
    )


@pytest.mark.parametrize("ranges", [None, [], [(-1, 0, 1)], [(1, -1, 1)], [(1, 2, 2)], [(1, 4, 2)]])
def test_invalid_frame_selection(ranges):
    with pytest.raises(ValueError, match="frame_selection"):
        FrameSelectionConfig(ranges=ranges)


def test_streaming_rejects_frame_selection():
    with pytest.raises(ValueError, match="frame_selection"):
        DatasetConfig(
            repo_id="test/data", streaming=True, frame_selection=FrameSelectionConfig(intervention_only=True)
        )


@pytest.fixture(scope="module")
def rollout_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("rollout") / "dataset"
    dataset = LeRobotDataset.create(
        "test/data",
        root=root,
        fps=10,
        features={
            "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
            "control": {"dtype": "float32", "shape": (2,), "names": None},
            "intervention": {"dtype": "bool", "shape": (1,), "names": None},
        },
    )
    for episode in range(5):
        for frame in range(16):
            dataset.add_frame(
                {
                    "task": f"task_{episode % 2}",
                    "observation.state": np.array([episode, frame], dtype=np.float32),
                    "control": np.array([episode, frame], dtype=np.float32),
                    "intervention": np.array([episode == 1 and 8 <= frame < 14]),
                }
            )
        dataset.save_episode()
    dataset.finalize()
    return root


@pytest.mark.parametrize("mode,expected", [("actions", [8, 9, 10]), ("anchor", list(range(8, 14)))])
def test_training_selection_preserves_history_eval_and_resume(rollout_root, tmp_path, mode, expected):
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="test/data",
            root=str(rollout_root),
            episodes=[0, 2, 1, 4, 3],
            exclude_episodes=[0],
            eval_split=0.5,
            frame_selection=FrameSelectionConfig(intervention_only=True, mode=mode),
        ),
        policy=SimpleNamespace(
            observation_delta_indices=[-1, 0], action_delta_indices=[0, 1, 2, 3], reward_delta_indices=None
        ),
        rename_map={"control": "action"},
        batch_size=2,
        num_workers=0,
    )
    cfg.parallelism.resolve(1)
    dims = SimpleNamespace(device_type="cpu", dp_world_size=1)
    dataset, evaluation = make_train_eval_datasets(cfg)
    train, held_out = make_dataloaders(cfg, dataset, evaluation, 0, dims)
    assert len(train.sampler) == len(expected)
    assert [i for batch in held_out for i in batch["index"].tolist()] == list(range(48, 80))

    batches = list(train)
    assert sorted(i for batch in batches for i in batch["index"].tolist()) == [16 + i for i in expected]
    for batch in batches:
        for frame, state, action in zip(
            batch["frame_index"], batch["observation.state"], batch["control"], strict=True
        ):
            assert state[:, 1].tolist() == [frame - 1, frame]
            if mode == "actions":
                assert action[:, 1].tolist() == list(range(int(frame), int(frame) + 4))

    # Resume one batch into the second shuffled epoch, including a short last batch.
    reference = [batch["index"].tolist() for batch in train]
    step = len(batches) + 1
    cfg.resume = True
    cfg.checkpoint_path = tmp_path
    save_training_metadata(step, tmp_path / TRAINING_STATE_DIR, cfg)
    resumed, _ = make_dataloaders(cfg, dataset, evaluation, step, dims)
    assert [batch["index"].tolist() for batch in resumed] == reference[1:]
    assert [batch["index"].tolist() for batch in resumed] == [batch["index"].tolist() for batch in train]


@pytest.mark.parametrize(
    "policy,expected",
    [
        # Flux3 reads two preceding commands as context for its 17 targets.
        (Flux3Config(device="cpu", n_obs_steps=2, chunk_size=17, n_action_steps=17), [8]),
        # Diffusion supervises its entire 16-step window, including the action at offset -1.
        (DiffusionConfig(device="cpu", n_obs_steps=2, horizon=16, n_action_steps=8), [9, 10]),
    ],
)
def test_action_history_and_supervision(tmp_path, lerobot_dataset_factory, policy, expected):
    source = lerobot_dataset_factory(
        root=tmp_path / "data", total_episodes=1, total_frames=32, use_videos=False
    )
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=source.repo_id,
            root=str(source.root),
            frame_selection=FrameSelectionConfig(ranges=[(0, 8, 25)]),
        ),
        rename_map={
            "state": "observation.state",
            "laptop": "observation.images.top",
            "phone": "observation.images.wrist",
        },
        policy=policy,
        num_workers=0,
    )
    dataset, _ = make_train_eval_datasets(cfg)
    train, _ = make_dataloaders(cfg, dataset, None, 0, SimpleNamespace(device_type="cpu"))
    assert sorted(train.sampler) == expected
    assert dataset[expected[0]]["action"].shape[0] == len(policy.action_delta_indices)


def test_ranges_intersect_interventions_and_trim_only_episode_edges(rollout_root):
    dataset = LeRobotDataset("test/data", root=rollout_root, episodes=[1, 4])
    selection = FrameSelectionConfig(
        ranges=[(0, 1, 3), (1, 5, 9), (1, 8, 10), (1, 11, 15), (4, 8, 10)], intervention_only=True
    )
    sampler = EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"],
        dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes,
        drop_n_first_frames=1,
        drop_n_last_frames=3,
        absolute_to_relative_idx=dataset.absolute_to_relative_idx,
        frame_masks=resolve_frame_masks(dataset, selection, {"control": "action"}),
    )
    assert list(sampler) == [8, 9, 11, 12]


@pytest.mark.parametrize(
    "offsets,expected",
    [
        ([-2, 0, 2], [0, 2, 4]),  # holes at 1 and 3 are not targets
        ([2], [0, 2]),  # only padding at anchor 4
        ([-2], [2, 4]),  # only padding at anchor 0
        ([-1, 0], [0]),  # negative target before the episode is padding
        ([0, 1], [4]),  # padding at the end cannot read into the next episode
        ([-10, 10], []),
    ],
)
def test_sparse_action_offsets_and_padding(offsets, expected):
    dataset = SimpleNamespace(
        meta=SimpleNamespace(episodes={"dataset_from_index": [0, 5], "dataset_to_index": [5, 10]}),
        episodes=None,
        features={"action": {}},
        fps=10,
        delta_timestamps={"action": [i / 10 for i in offsets]},
        absolute_to_relative_idx=None,
    )
    selection = FrameSelectionConfig(ranges=[(0, 0, 1), (0, 2, 3), (0, 4, 5)])
    masks = resolve_frame_masks(dataset, selection, {})
    assert np.flatnonzero(masks[0]).tolist() == expected
    if not expected:
        with pytest.raises(ValueError, match="No valid training samples"):
            EpisodeAwareSampler([0, 5], [5, 10], frame_masks=masks)


@pytest.mark.parametrize(
    "storage,columns,error",
    [
        ("lance", {}, "Parquet"),
        ("lerobot", {"other": [True]}, "intervention"),
        ("lerobot", {"intervention": [1]}, "boolean"),
        ("lerobot", {"intervention": [True, None]}, "boolean"),
    ],
)
def test_intervention_requires_boolean_column(storage, columns, error):
    dataset = SimpleNamespace(
        meta=SimpleNamespace(
            storage_format=storage, episodes={"dataset_from_index": [0], "dataset_to_index": [1]}
        ),
        hf_dataset=Dataset.from_dict(columns),
    )
    with pytest.raises(ValueError, match=error):
        resolve_frame_masks(dataset, FrameSelectionConfig(intervention_only=True), {})


@pytest.mark.parametrize("interval", [(5, 0, 1), (1, 8, 17)])
def test_ranges_outside_original_episodes_fail(rollout_root, interval):
    dataset = LeRobotDataset("test/data", root=rollout_root, episodes=[1])
    with pytest.raises(ValueError, match="outside the dataset"):
        resolve_frame_masks(dataset, FrameSelectionConfig(ranges=[interval]), {})
