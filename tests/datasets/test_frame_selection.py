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

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import pyarrow as pa

from lerobot.common.train_utils import save_training_metadata
from lerobot.configs import DatasetConfig, FrameSelectionConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import EpisodeAwareSampler, LeRobotDataset, make_train_eval_datasets
from lerobot.datasets.sampler import _action_anchors, _intervention_column
from lerobot.policies import DiffusionConfig, Flux3Config
from lerobot.scripts.lerobot_train import make_dataloaders
from lerobot.utils.constants import TRAINING_STATE_DIR

pytestmark = pytest.mark.dataset


@pytest.fixture(scope="module")
def rollout(tmp_path_factory):
    root = tmp_path_factory.mktemp("rollout") / "dataset"
    vector = {"dtype": "float32", "shape": (2,), "names": None}
    features = {
        "observation.state": vector,
        "control": vector,
        "intervention": {"dtype": "bool", "shape": (1,), "names": None},
    }
    ds = LeRobotDataset.create("test/data", root=root, fps=10, features=features)
    for episode in range(3):
        for frame in range(16):
            value = np.array([episode, frame], dtype=np.float32)
            human = np.array([episode == 1 and 8 <= frame < 14])
            ds.add_frame(
                {"task": "pick", "observation.state": value, "control": value, "intervention": human}
            )
        ds.save_episode()
    ds.finalize()
    # Train on episode 1 and validate on episode 2, keeping the original frame numbers.
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="test/data", root=str(root), exclude_episodes=[0], eval_split=0.5),
        policy=SimpleNamespace(
            observation_delta_indices=[-1, 0], action_delta_indices=[0, 1, 2, 3], reward_delta_indices=None
        ),
        rename_map={"control": "action"},
        batch_size=2,
        num_workers=0,
    )
    return cfg, *make_train_eval_datasets(cfg)


@pytest.fixture
def training(rollout):
    cfg, train, validation = rollout
    return deepcopy(cfg), train, validation


@pytest.mark.parametrize(
    "mode,expected", [(None, range(16)), ("anchor", range(8, 14)), ("actions", range(8, 11))]
)
def test_training_frames_preserve_history_and_validation(training, mode, expected):
    cfg, dataset, validation = training
    if mode is not None:
        cfg.dataset.frame_selection = FrameSelectionConfig(intervention_only=True, mode=mode)
    train, held_out = make_dataloaders(cfg, dataset, validation, 0, SimpleNamespace(device_type="cpu"))
    assert train.sampler.indices == list(expected)
    assert [i for batch in held_out for i in batch["index"].tolist()] == list(range(32, 48))
    for batch in train:
        frames = batch["frame_index"]
        assert batch["index"].tolist() == (16 + frames).tolist()
        assert batch["observation.state"][:, 0, 1].tolist() == (frames - 1).clamp_min(0).tolist()
        if mode == "actions":
            assert batch["control"][:, -1, 1].tolist() == (frames + 3).tolist()


def test_resume_with_selected_frames(training, tmp_path):
    cfg, dataset, _ = training
    cfg.dataset.frame_selection = FrameSelectionConfig(intervention_only=True)
    dims = SimpleNamespace(device_type="cpu", dp_world_size=1)
    train, _ = make_dataloaders(cfg, dataset, None, 0, dims)
    step = len(train) + 1  # one batch into the next epoch
    train.sampler.set_epoch(1)
    reference = list(train.sampler)
    cfg.resume = True
    cfg.checkpoint_path = tmp_path
    cfg.parallelism.resolve(1)
    save_training_metadata(step, tmp_path / TRAINING_STATE_DIR, cfg)
    resumed, _ = make_dataloaders(cfg, dataset, None, step, dims)
    assert list(resumed.sampler) == reference[cfg.batch_size :]
    assert list(resumed.sampler) == list(train.sampler)


@pytest.mark.parametrize(
    "policy,expected",
    [
        (Flux3Config(device="cpu", n_obs_steps=2, chunk_size=17, n_action_steps=17), [8]),
        (DiffusionConfig(device="cpu", n_obs_steps=2, horizon=16, n_action_steps=8), [9, 10]),
    ],
)
def test_action_history_and_supervision(tmp_path, lerobot_dataset_factory, policy, expected):
    # Flux3 uses past commands as context. Diffusion also supervises the action at -1.
    ds = lerobot_dataset_factory(root=tmp_path / "data", total_episodes=1, total_frames=32, use_videos=False)
    selection = FrameSelectionConfig(ranges=[(0, 8, 25)])
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=ds.repo_id, root=str(ds.root), frame_selection=selection),
        policy=policy,
        rename_map={"laptop": "observation.images.top"},
        num_workers=0,
    )
    dataset, _ = make_train_eval_datasets(cfg)
    assert EpisodeAwareSampler.for_training(dataset, cfg).indices == expected
    assert dataset[expected[0]]["action"].shape[0] == len(policy.action_delta_indices)


def test_ranges_intersect_interventions_and_trim_only_episode_edges(training):
    cfg, ds, _ = training
    cfg.dataset.frame_selection = FrameSelectionConfig(
        ranges=[(0, 1, 3), (1, 5, 9), (1, 8, 10), (1, 11, 15), (2, 8, 10)],
        intervention_only=True,
        mode="anchor",
    )
    cfg.policy.drop_n_first_frames = 1
    cfg.policy.drop_n_last_frames = 3
    assert EpisodeAwareSampler.for_training(ds, cfg).indices == [8, 9, 11, 12]


@pytest.mark.parametrize(
    "offsets,expected",
    [
        ([-2, 0, 2], [0, 2, 4]),
        ([-1, 0], [0]),
        ([0, 1], [4]),
        ([-10, 10], []),  # Padding alone is never a target.
    ],
)
def test_sparse_action_offsets_and_padding(offsets, expected):
    selected = np.array([True, False, True, False, True])
    assert np.flatnonzero(_action_anchors(selected, offsets)).tolist() == expected


@pytest.mark.parametrize(
    "storage,columns,error",
    [
        ("lance", {}, "Parquet"),
        ("lerobot", {"other": [True]}, "intervention"),
        ("lerobot", {"intervention": [1]}, "boolean"),
        ("lerobot", {"intervention": [True, None]}, "boolean"),
    ],
)
def test_invalid_intervention_column(storage, columns, error):
    dataset = SimpleNamespace(
        meta=SimpleNamespace(storage_format=storage), hf_dataset=SimpleNamespace(data=pa.table(columns))
    )
    with pytest.raises(ValueError, match=error):
        _intervention_column(dataset)


@pytest.mark.parametrize(
    "interval,error", [((3, 0, 1), "outside"), ((1, 8, 17), "outside"), ((0, 1, 5), "No valid")]
)
def test_invalid_or_empty_range(training, interval, error):
    cfg, ds, _ = training
    cfg.dataset.frame_selection = FrameSelectionConfig(ranges=[interval])
    with pytest.raises(ValueError, match=error):
        EpisodeAwareSampler.for_training(ds, cfg)
