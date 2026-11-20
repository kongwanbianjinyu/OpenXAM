"""Which episodes keep their actions.

Training on action-free video needs demonstrations whose actions are withheld. The choice is
made per episode, once, so that an episode is either labeled or not for the whole run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np


class ActionLabels:
    """The labeled episodes of every dataset, in the order the datasets were given.

    Either ``fraction`` keeps that share of the episodes of each dataset, drawn with
    ``seed``, or ``label_file`` lists the labeled episodes, ``{"<dataset>": [episode ids]}``,
    for splits that must be balanced over tasks. A dataset is named in the file by its
    directory as given in the config, or by the last part of it.
    """

    def __init__(
        self,
        episodes: Mapping[str, Sequence[int]],
        fraction: Optional[float] = None,
        seed: int = 0,
        label_file: Optional[str] = None,
    ):
        if (fraction is None) == (label_file is None):
            raise ValueError("Give exactly one of `action_label_fraction` and `action_label_file`.")
        self.labeled: list[frozenset] = []
        if label_file is not None:
            table = json.loads(Path(label_file).read_text())
            for name, available in episodes.items():
                key = name if name in table else Path(str(name)).name
                if key not in table:
                    raise KeyError(f"`{label_file}` has no entry for dataset `{name}`.")
                chosen = frozenset(int(episode) for episode in table[key])
                unknown = sorted(chosen - {int(episode) for episode in available})
                if unknown:
                    raise ValueError(f"`{label_file}` lists episodes that `{name}` does not train on: {unknown[:10]}")
                self.labeled.append(chosen)
        else:
            if not 0.0 < float(fraction) <= 1.0:
                raise ValueError(f"`action_label_fraction` must be in (0, 1], got {fraction}.")
            for index, available in enumerate(episodes.values()):
                ordered = np.sort(np.asarray(list(available), dtype=np.int64))
                count = max(1, int(round(float(fraction) * len(ordered))))
                rng = np.random.default_rng([int(seed), index])
                self.labeled.append(frozenset(int(episode) for episode in rng.permutation(ordered)[:count]))

    @classmethod
    def build(
        cls,
        episodes: Mapping[str, Sequence[int]],
        fraction: Optional[float] = None,
        seed: int = 0,
        label_file: Optional[str] = None,
    ) -> Optional["ActionLabels"]:
        """None when every episode keeps its actions, which leaves samples as they were."""
        if label_file is None and (fraction is None or float(fraction) >= 1.0):
            return None
        return cls(episodes, None if label_file is not None else fraction, seed, label_file)

    def has_action(self, dataset_index: int, episode_index: int) -> bool:
        return int(episode_index) in self.labeled[int(dataset_index)]
