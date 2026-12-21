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

import draccus
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.default import DatasetConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.datasets.sampler import EpisodeAwareSampler  # noqa: E402
from lerobot.datasets.utils import frame_segment_bounds, resolve_frame_segments  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_REPO_ID  # noqa: E402

pytestmark = pytest.mark.dataset

STATE = "state"  # the fixture datasets store proprioception under this key

# Episodes of 10, 20 and 30 frames.
EP_FROM, EP_TO = [0, 10, 30], [10, 30, 60]


def test_resolve_frame_segments_merges_includes_and_subtracts_excludes():
    assert resolve_frame_segments(EP_FROM, EP_TO) is None

    segments = resolve_frame_segments(
        EP_FROM,
        EP_TO,
        frame_ranges={1: [[12, 15], [2, 6], [5, 8]], 2: [[0, 30]]},
        exclude_frame_ranges={1: [[3, 4]], 0: [[0, 10]], 2: [[10, 20]]},
    )
    # Merged, exclusions subtracted, absolute frame numbers.
    assert segments == {0: [], 1: [(12, 13), (14, 18), (22, 25)], 2: [(30, 40), (50, 60)]}
    assert frame_segment_bounds(segments, 1, 17) == (14, 18)
    assert frame_segment_bounds(segments, 1, 13) is None  # excluded frame
    assert frame_segment_bounds(segments, 0, 5) is None  # whole episode excluded
    assert frame_segment_bounds(segments, 2, 59) == (50, 60)
    assert frame_segment_bounds(None, 1, 17) is None

    # Unselected episodes: validated, not applied.
    assert resolve_frame_segments(EP_FROM, EP_TO, frame_ranges={1: [[0, 5]], 2: [[0, 5]]}, episodes=[2]) == {
        2: [(30, 35)]
    }
    with pytest.raises(ValueError, match="names episode 3"):
        resolve_frame_segments(EP_FROM, EP_TO, frame_ranges={3: [[0, 1]]}, episodes=[0])
    with pytest.raises(ValueError, match=r"frame_ranges\[1\] window \[5, 21\]"):
        resolve_frame_segments(EP_FROM, EP_TO, frame_ranges={1: [[5, 21]]})
    with pytest.raises(ValueError, match=r"exclude_frame_ranges\[0\] window \[4, 4\]"):
        resolve_frame_segments(EP_FROM, EP_TO, exclude_frame_ranges={0: [[4, 4]]})


def test_sampler_treats_frame_segments_like_episodes():
    segments = {1: [(12, 16), (20, 30)], 2: []}
    sampler = EpisodeAwareSampler(EP_FROM, EP_TO, frame_segments=segments)
    assert sampler.indices == list(range(0, 10)) + [12, 13, 14, 15] + list(range(20, 30))

    # drop_n_first / drop_n_last apply per segment.
    sampler = EpisodeAwareSampler(
        EP_FROM, EP_TO, drop_n_first_frames=1, drop_n_last_frames=3, frame_segments=segments
    )
    assert sampler.indices == list(range(1, 7)) + list(range(21, 27))
    assert len(sampler) == 12

    sampler = EpisodeAwareSampler(
        EP_FROM,
        EP_TO,
        episode_indices_to_use=[1],
        frame_segments=segments,
        absolute_to_relative_idx={abs_idx: abs_idx - 10 for abs_idx in range(10, 30)},
    )
    assert sampler.indices == [2, 3, 4, 5] + list(range(10, 20))

    with pytest.raises(ValueError, match="No valid frames remain"):
        EpisodeAwareSampler(EP_FROM, EP_TO, episode_indices_to_use=[2], frame_segments=segments)


def test_dataset_pads_temporal_windows_at_segment_bounds(tmp_path, lerobot_dataset_factory):
    root = tmp_path / "dataset"
    lerobot_dataset_factory(
        root=root, total_episodes=2, total_frames=100, use_videos=False, camera_features={}
    )
    delta_timestamps = {STATE: [-1 / DEFAULT_FPS, 0.0], ACTION: [0.0, 1 / DEFAULT_FPS, 2 / DEFAULT_FPS]}
    reference = LeRobotDataset(DUMMY_REPO_ID, root=root, delta_timestamps=delta_timestamps)
    ep0_end = int(reference.meta.episodes[0]["dataset_to_index"])

    dataset = LeRobotDataset(
        DUMMY_REPO_ID,
        root=root,
        delta_timestamps=delta_timestamps,
        frame_ranges={0: [[10, 20]]},
        exclude_frame_ranges={0: [[14, 15]]},
    )
    assert dataset.frame_segments == {0: [(10, 14), (15, 20)]}
    assert len(dataset) == len(reference)  # every frame stays addressable

    # Segment end: action window padded like at an episode end.
    item = dataset[13]
    assert torch.equal(item[ACTION], reference[13][ACTION][0].expand(3, -1))
    assert item[f"pad.time.{ACTION}"].tolist() == [False, True, True]
    assert item[f"pad.time.{STATE}"].tolist() == [False, False]
    # Segment start: past observation padded like at an episode start.
    item = dataset[15]
    assert torch.equal(item[STATE], reference[15][STATE][1].expand(2, -1))
    assert item[f"pad.time.{STATE}"].tolist() == [True, False]
    assert item[f"pad.time.{ACTION}"].tolist() == [False, False, False]
    # Excluded frames and unfiltered episodes keep episode bounds.
    for idx in (14, 5, ep0_end - 1, ep0_end + 3):
        for key in (ACTION, STATE, f"pad.time.{ACTION}", f"pad.time.{STATE}"):
            assert torch.equal(dataset[idx][key], reference[idx][key]), (idx, key)
    batched = dataset.__getitems__([13, 15])
    assert batched[0][f"pad.time.{ACTION}"].tolist() == [False, True, True]
    assert batched[1][f"pad.time.{STATE}"].tolist() == [True, False]

    subset = LeRobotDataset(DUMMY_REPO_ID, root=root, episodes=[1], frame_ranges={0: [[0, 5]], 1: [[3, 9]]})
    assert subset.frame_segments == {1: [(ep0_end + 3, ep0_end + 9)]}
    sampler = EpisodeAwareSampler(
        subset.meta.episodes["dataset_from_index"],
        subset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=subset.episodes,
        absolute_to_relative_idx=subset.absolute_to_relative_idx,
        frame_segments=subset.frame_segments,
    )
    assert [int(subset[idx]["frame_index"]) for idx in sampler] == list(range(3, 9))

    with pytest.raises(ValueError, match="window \\[90, 120\\]"):
        LeRobotDataset(DUMMY_REPO_ID, root=root, frame_ranges={1: [[90, 120]]})


def test_dataset_config_frame_ranges_decode_from_json_and_reject_streaming():
    payload = {
        "repo_id": "lab/pick_cup",
        "frame_ranges": {"1": [[10, 100], [150, 200]]},
        "exclude_frame_ranges": {"1": [[50, 53]]},
    }
    cfg = draccus.decode(DatasetConfig, payload)
    assert cfg.frame_ranges == {1: [[10, 100], [150, 200]]}
    assert cfg.exclude_frame_ranges == {1: [[50, 53]]}
    restored = draccus.decode(DatasetConfig, draccus.encode(cfg))
    assert (restored.frame_ranges, restored.exclude_frame_ranges) == (
        cfg.frame_ranges,
        cfg.exclude_frame_ranges,
    )
    with pytest.raises(ValueError, match="not supported with dataset.streaming"):
        DatasetConfig(repo_id="lab/pick_cup", streaming=True, frame_ranges={0: [[0, 1]]})
