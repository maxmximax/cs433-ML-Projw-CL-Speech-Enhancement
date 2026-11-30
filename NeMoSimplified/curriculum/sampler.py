"""Curriculum sampler: decides which training clips the DataLoader loads in each epoch.

The DataLoader asks its sampler for a list of clip indices once per epoch.
This sampler only hands out clips whose difficulty level is unlocked so far:

    easy_first:  epochs 0-9 easy | 10-19 easy+medium | 20+ all
    hard_first:  epochs 0-9 hard | 10-19 hard+medium | 20+ all

Every epoch has the same length (the full train size). When only part of the
data is unlocked, its clips are repeated to fill the epoch.

Demo, from NeMoSimplified/:
    python3 -m curriculum.sampler ../data/pvqd_enh_chime/dataset_train.json
"""
import torch
from torch.utils.data import Sampler

from .difficulty import EASY, MEDIUM, HARD


class CurriculumSampler(Sampler):
    def __init__(self, levels, epochs_per_stage=10, order="easy_first", seed=0):
        if order not in ("easy_first", "hard_first"):
            raise ValueError(f"order must be 'easy_first' or 'hard_first', got {order!r}")
        # turns the list into a tensor so we can filter all clips in one operation instead of a loop
        self.levels = torch.as_tensor(levels)
        self.epochs_per_stage = epochs_per_stage
        self.level_order = [EASY, MEDIUM, HARD] if order == "easy_first" else [HARD, MEDIUM, EASY]
        # include a seed so the shuffle can be reproducible
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        """Called by PyTorch Lightning at the start of every epoch."""
        self.epoch = epoch

    def allowed_levels(self):
        """Levels unlocked at the current epoch, e.g. [EASY, MEDIUM]."""
        # integer div -> epochs 0-9 gives stage 0, epochs 10-19 give stage 1, etc 
        stage = self.epoch // self.epochs_per_stage
        # stage 0 unlocks 1 level, stage 1 unlocks 2 and stage 2 unlocks 3
        # capped at 3 since no more levels exist 
        n_unlocked = min(stage + 1, len(self.level_order))
        #[:n] takes the first n levels in curriculum order. For easy-first at stage 1 that's [EASY, MEDIUM].
        return self.level_order[:n_unlocked]

    def __iter__(self):
        allowed = torch.tensor(self.allowed_levels())
        # gives one true/false per clip -> is this clip's level unlocked?
        # returns the positions of the true ones, which are the clip indices 
        # flattens to a 1D list
        pool = torch.nonzero(torch.isin(self.levels, allowed)).flatten()
        if len(pool) == 0:
            raise RuntimeError(f"no clips with levels {allowed.tolist()}")
        print(f"[curriculum] epoch {self.epoch}: levels {allowed.tolist()} unlocked, {len(pool)} clips", flush=True)

        # random seed generator -> same epoch always gives the same order
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        # every epoch contains exactly 1410 clips but not all 1410 different clips are unlocked at each stage
        # at stage 0 only easy clips are unlocked which gives us 509 different clips
        # so we would need 1410 / 509 = 2.77, rounded up to 3 copies of each clip 
        n_copies = -(-len(self) // len(pool)) 
        
        # randperm(n) gives a random permutation of 0 ... n-1 -> used to shuffle the pool 
        """
        Say only 4 clips are unlocked, pool = [A, B, C, D], but the epoch must have 10 items.
        
        1. How many copies do we need? 10 / 4 = 2.5. 
        Two copies give only 8 items, which is too few, so we round up to 3 copies.
        
        2. Make 3 copies, each shuffled differently:
        copy 1: [C, A, D, B]
        copy 2: [B, D, A, C]
        copy 3: [D, C, B, A]

        3. Glue them end to end (that's what torch.cat does):
        [C, A, D, B,  B, D, A, C,  D, C, B, A]    ← 12 items

        4. That's 2 too many, so keep the first 10 (that's [: len(self)]):
        [C, A, D, B,  B, D, A, C,  D, C]          ← 10 items
                                            ✂ B, A dropped
                                            
        Result: every easy clip appears 2 or 3 times, never 0 or 5. 
        That's more even than random draws with replacement.
        """
        chunks = [pool[torch.randperm(len(pool), generator=g)] for _ in range(n_copies)]
        indices = torch.cat(chunks)[: len(self)]
        return iter(indices.tolist())

    def __len__(self):
        return len(self.levels)


if __name__ == "__main__":
    import sys
    from collections import Counter

    from .difficulty import LEVEL_NAMES, load_levels

    levels = load_levels(sys.argv[1])
    for order in ("easy_first", "hard_first"):
        sampler = CurriculumSampler(levels, order=order)
        print(order)
        for epoch in (0, 10, 20):
            sampler.set_epoch(epoch)
            idx = list(sampler)
            mix = Counter(LEVEL_NAMES[levels[i]] for i in idx)
            print(f"  epoch {epoch:>2}: {len(idx)} indices, {len(set(idx))} distinct, {dict(mix)}")
