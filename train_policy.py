"""Train a goal-conditioned policy of the paper: GCIQL (its weights are also Blind-GCIQL's) or GCBC.

The recipe comes from ``configs/methods/<method>.yaml`` and the episodes from
``configs/data/<dataset>.yaml``; ``key=value`` arguments override either::

    python train_policy.py --method gciql --dataset pdoom dataset.root=/data/PADoom \\
        [--out runs/gciql_pdoom_s43] [train.seed=43 ...]

Its training keys are ``train.steps`` and ``train.device`` (``cuda`` or ``cpu``), where the world
models' are ``train.total_steps`` and ``train.accelerator``. ``--out`` (default
``runs/<method>_<dataset>_s<seed>``) must not hold a run already: a policy run does not resume.

The whole procedure:

1. numpy and torch are seeded with ``train.seed``;
2. every frame but the last of each training episode is decoded, downsampled to 48 x 64 and kept
   in a :class:`~jepath.data.dataloader.FrameCache` in device memory (PADoom: 1,478,919 frames,
   13.6 GB; the test split, for the diagnostics: 185,791 frames, 1.7 GB), with its pose and
   action (``train.frame_cache`` keeps the decoded frames on disk for later runs); a
   :class:`~jepath.data.dataloader.TransitionSampler` seeded with ``train.seed`` draws
   relabelled transitions from it: a window of 10 consecutive records of one episode, the goal is
   the window's last position, the state one of the 9 records before it;
3. ``train.steps`` times: a batch of ``train.batch_size`` transitions, ``policy.losses(batch)``
   (one named loss per optimizer), every gradient zeroed, one backward of the sum of the losses,
   the optimizers stepped in the order of ``policy.configure_optimizers``, ``policy.post_step()``
   (the target critics of GCIQL);
4. every ``train.log_every_steps``, the running averages of the losses (exponential, factor 0.98)
   and the diagnostics of ``policy.validation_metrics`` on 512 test transitions go to
   ``<out>/train_log.jsonl`` and to the log;
5. the weights after the last step go to ``<out>/checkpoints/step_<steps>.pt``.

The policy is never run in the simulator during training and no checkpoint is selected: the
result is the last step. Training is not bit-reproducible: cuDNN benchmarks and picks its fastest
convolution kernels, as in the paper's runs. The paper's runs also drew their own 585 training
episodes per map from a larger pool of collected episodes, so a policy trained on the released
PADoom split is a new sample of the same recipe. Evaluate with ``eval_planning.py``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from omegaconf import OmegaConf

from jepath.checkpoint import save_checkpoint
from jepath.config import load_run_config
from jepath.data.dataloader import FrameCache, TransitionSampler, build_dataset
from jepath.data.spec import DataSpec
from jepath.data.stats import training_stats
from jepath.methods import build_method

log = logging.getLogger("train_policy")

#: Weight of the past in the logged running average of each loss.
AVERAGE_DECAY = 0.98
#: Test transitions behind each logged diagnostic.
VAL_BATCH_SIZE = 512


def frame_cache(
    dataset_cfg: Mapping[str, Any],
    spec: DataSpec,
    split: str,
    train: Mapping[str, Any],
    device: torch.device,
) -> FrameCache:
    """The frame cache of the ``"train"`` or ``"val"`` transitions."""
    prefix = train["frame_cache"]
    return build_dataset(
        dataset_cfg,
        spec,
        split,
        device=device,
        cache_path=None if prefix is None else f"{prefix}_{split}",
    )


def train(cfg: Mapping[str, Any], out: Union[str, Path]) -> Path:
    """Train the policy of ``cfg`` into ``out``; return the final checkpoint."""
    out = Path(out)
    t = cfg["train"]
    seed, steps, batch_size = int(t["seed"]), int(t["steps"]), int(t["batch_size"])
    log_every = int(t["log_every_steps"])
    if steps < 1:
        raise ValueError(f"train.steps must be at least 1, got {steps}")
    if (out / "train_log.jsonl").exists() or (out / "checkpoints").exists():
        raise SystemExit(f"{out} holds a run already (a policy run does not resume): new --out")
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(t["device"])
    # As in the paper's runs: cuDNN times its convolution kernels and keeps the fastest.
    torch.backends.cudnn.benchmark = True

    spec = DataSpec.from_config(cfg["data"])
    if spec.regime != "transitions":
        raise ValueError(f"{cfg['method']}: a policy trains on transitions, not {spec.regime!r}")
    stats = training_stats(cfg["dataset"], spec)
    cache = frame_cache(cfg["dataset"], spec, "train", t, device)
    sampler = TransitionSampler(cache, window=spec.clip_len, seed=seed)
    log.info("training transitions: %d episodes, %d frames", len(cache.stems), len(cache))
    val_cache = frame_cache(cfg["dataset"], spec, "val", t, device)
    # Its own random stream: the training batches do not depend on the diagnostics.
    val_sampler = TransitionSampler(val_cache, window=spec.clip_len, seed=seed + 1)

    policy = build_method(cfg, stats).to(device).train()
    optimizers = policy.configure_optimizers(cfg)
    log.info(
        "%s: %s trainable parameters; optimizers %s",
        cfg["method"],
        f"{sum(p.numel() for p in policy.parameters() if p.requires_grad):,}",
        list(optimizers),
    )

    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(dict(cfg)), out / "config.yaml")
    averages: dict[str, float] = {}
    start = time.perf_counter()
    with open(out / "train_log.jsonl", "w") as train_log:
        for step in range(1, steps + 1):
            losses = policy.losses(sampler.sample(batch_size))
            if list(losses) != list(optimizers):
                raise KeyError(f"losses {list(losses)} do not match optimizers {list(optimizers)}")
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            for optimizer in optimizers.values():
                optimizer.step()
            policy.post_step()

            for name, loss in losses.items():
                value = float(loss.detach())
                past = averages.get(name, value)
                averages[name] = AVERAGE_DECAY * past + (1 - AVERAGE_DECAY) * value
            if step % log_every == 0:
                metrics = policy.validation_metrics(val_sampler.sample(VAL_BATCH_SIZE))
                row = {
                    "step": step,
                    "steps_per_second": step / (time.perf_counter() - start),
                    **{f"loss_{name}": value for name, value in averages.items()},
                    **{f"val_{name}": value for name, value in metrics.items()},
                }
                train_log.write(json.dumps(row) + "\n")
                train_log.flush()
                log.info("  ".join(f"{k} {v:.6g}" for k, v in row.items()))
    return save_checkpoint(
        out / "checkpoints" / f"step_{steps:07d}.pt",
        policy,
        step=steps,
        source={"script": "train_policy.py"},
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--method", required=True, help="configs/methods/<name>.yaml (gciql, gcbc, blind_gciql)"
    )
    parser.add_argument("--dataset", required=True, help="configs/data/<name>.yaml, or a yaml path")
    parser.add_argument(
        "--out", type=Path, help="run directory (default runs/<method>_<dataset>_s<seed>)"
    )
    parser.add_argument(
        "overrides", nargs="*", help="key=value overrides of the merged configuration"
    )
    # Intermixed: overrides may come before and after --out, as in train_world_model.py.
    args = parser.parse_intermixed_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    cfg = load_run_config(args.method, args.dataset, args.overrides)
    out = args.out
    if out is None:
        name = f"{Path(args.method).stem}_{cfg['dataset']['name']}_s{cfg['train']['seed']}"
        out = Path("runs") / name
    path = train(cfg, out)
    log.info("done: %s", path)


if __name__ == "__main__":
    main()
