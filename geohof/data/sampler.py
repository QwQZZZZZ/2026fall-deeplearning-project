"""Samplers that keep all views of an object together and shard across ranks."""
from __future__ import annotations

from typing import Iterator, List, Optional

import numpy as np
from torch.utils.data import Sampler


class ObjectViewSampler(Sampler[int]):
    """Yield flat dataset indices ordered by object, then by view.

    Grouping views of the same object is important for two reasons:

    * the dense geodesic matrix is computed once per object and then reused for
      all of its views;
    * the per-object LRU cache in the dataset is hit ~``num_views`` times per
      miss instead of thrashing.

    With ``world_size > 1`` the *objects* are sharded across ranks (so ranks do
    not see the same object), while every rank iterates all views of its own
    objects.
    """

    def __init__(
        self,
        num_objects: int,
        num_views: int,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        max_objects: Optional[int] = None,
    ):
        self.num_objects = int(num_objects)
        self.num_views = int(num_views)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.max_objects = max_objects
        self.epoch = 0
        self.start_index = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_start(self, start_index: int) -> None:
        """Skip the first ``start_index`` indices of the next iterations.

        Used to resume in the middle of an epoch: the order only depends on
        ``seed + epoch``, so skipping reproduces the remainder of the epoch
        without loading the samples that were already consumed.
        """
        self.start_index = max(0, int(start_index))

    def __len__(self) -> int:
        count = self.num_objects
        if self.max_objects is not None:
            count = min(count, int(self.max_objects))
        if self.world_size > 1:
            count = len(range(self.rank, count, self.world_size))
        return count * self.num_views

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        objects = np.arange(self.num_objects)
        if self.shuffle:
            objects = rng.permutation(objects)
        if self.max_objects is not None:
            objects = objects[: int(self.max_objects)]
        if self.world_size > 1:
            objects = objects[self.rank :: self.world_size]
        skip_objects, skip_views = divmod(self.start_index, self.num_views)
        for object_index in objects[skip_objects:]:
            base = int(object_index) * self.num_views
            for view in range(skip_views, self.num_views):
                yield base + view
            skip_views = 0
