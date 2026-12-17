"""Train a world model of the paper: JEPath, JEPA-WM, DINO-WM, TS, NWM or RAE-NWM.

One explicit loop, the same for every world model; each method brings its own loss
(``training_step``), optimizer (``configure_optimizers``) and data requirements (``data``). The
recipe comes from ``configs/methods/<method>.yaml`` and the episodes from
``configs/data/<dataset>.yaml``; ``key=value`` arguments override either::

    python train_world_model.py --method jepath --dataset pdoom dataset.root=/data/PADoom \\
        [--out runs/jepath_pdoom_s84925] [train.devices=1 ...]

What one optimizer step does (``g`` = updates already done, the step the schedule is read at):

1. ``accumulate = batch_size / (devices x per_device_batch_size)`` micro-batches, each through
   ``training_step`` under the precision of ``train.precision`` (``bf16-mixed``: bf16 autocast,
   fp32 weights and gradients, no gradient scaler; ``32``: plain fp32, a method may still apply
   its own autocast inside), then ``backward(loss / accumulate)`` outside the autocast;
2. gradients are averaged over devices, clipped to ``optim.grad_clip_norm`` (global L2 norm over
   every optimized tensor; ``null`` = no clipping), the optimizers step at the learning rate
   ``base_lr x lr_factor(g)``, and ``on_after_optimizer_step`` runs (weight averaging);
3. at fixed steps the loop logs, validates (a log, never a checkpoint selector) and saves.

Training items are read in an order that is a pure function of ``(seed, epoch)``: a fresh
permutation per epoch for the shuffled regimes, the dataset's own fixed order otherwise; with
several devices each reads every ``devices``-th item. A run interrupted at any saved step resumes
from ``<out>/last.pt`` at the same step, learning rate and position in the epoch; ``--out``
(default ``runs/<method>_<dataset>_s<seed>``) is refused for another method, dataset, model, data
regime or seed, and a finished run is not redone.
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterator, Mapping, Optional, Sequence

import torch
from lightning.fabric import Fabric
from omegaconf import OmegaConf
from torch import Tensor
from torch.utils.data import Sampler

from jepath.checkpoint import save_checkpoint
from jepath.config import load_run_config
from jepath.data.dataloader import build_dataloader, build_dataset
from jepath.data.spec import DataSpec
from jepath.data.stats import training_stats
from jepath.methods import build_method
from jepath.methods.base import WorldModel
from jepath.optim import base_learning_rates, schedule_factor, set_lr

log = logging.getLogger("train_world_model")

#: Keys of the ``train:`` block of a method yaml (all required).
TRAIN_KEYS = (
    "accelerator",  # "gpu" | "cpu" | "auto"
    "devices",  # processes, one device each; > 1 runs DDP
    "seed",
    "precision",  # "bf16-mixed" | "32"
    "matmul_precision",  # torch.set_float32_matmul_precision: "highest" | "high"
    "total_steps",  # optimizer steps
    "batch_size",  # EFFECTIVE batch: devices x per_device_batch_size x accumulation
    "per_device_batch_size",
    "num_workers",  # data workers per device
    "log_every_steps",
    "val_every_steps",  # 0 = never on a step count
    "val_every_epoch",  # also validate after every full pass over the training items
    "val_reduction",  # "clip": mean over clips | "batch": mean of the per-batch means
    "save_steps",  # list of steps at which a checkpoint is written
    "resume_every_steps",  # cadence of <out>/last.pt; 0 = only at saves and at the end
)
PRECISIONS = ("bf16-mixed", "32")
RESUME_FORMAT = "jepath-resume-1"
#: Settings a run folder belongs to: resuming it with others would mix two trainings.
RUN_IDENTITY = ("method", "dataset", "model", "data")


# --------------------------------------------------------------------------- configuration
def check_config(cfg: Mapping[str, Any]) -> None:
    """Refuse a configuration the loop cannot run, before any process is started."""
    missing = [key for key in TRAIN_KEYS if key not in cfg["train"]]
    if missing:
        raise KeyError(
            f"train: block lacks {missing}; the keys the loop reads are {list(TRAIN_KEYS)}"
        )
    if "schedule" not in cfg or "grad_clip_norm" not in cfg["optim"]:
        raise KeyError(
            "a method yaml needs `schedule:` (null = constant) and `optim.grad_clip_norm`"
        )
    train = cfg["train"]
    if str(train["precision"]) not in PRECISIONS:  # `train.precision=32` arrives as an int
        raise ValueError(f"train.precision must be one of {PRECISIONS}, got {train['precision']!r}")
    if train["val_reduction"] not in ("clip", "batch"):
        raise ValueError(
            f"train.val_reduction must be 'clip' or 'batch', got {train['val_reduction']!r}"
        )
    accumulation(train["batch_size"], train["per_device_batch_size"], train["devices"])


def accumulation(batch_size: int, per_device: int, devices: int) -> int:
    """Micro-batches per optimizer step: ``devices x per_device x accumulation == batch_size``."""
    per_pass = per_device * devices
    if batch_size % per_pass:
        raise ValueError(
            f"train.batch_size {batch_size} is not a multiple of devices x per_device_batch_size "
            f"= {devices} x {per_device}"
        )
    return batch_size // per_pass


def every(step: int, period: int) -> bool:
    """``step`` is a positive multiple of ``period`` (``period`` 0 means never)."""
    return period > 0 and step % period == 0


# --------------------------------------------------------------------------- data
def is_shuffled(spec: DataSpec) -> bool:
    """Random windows, and sliding windows without a fixed order, are re-permuted every epoch."""
    if spec.regime == "transitions":
        raise ValueError("the `transitions` regime belongs to the policies: use train_policy.py")
    return spec.regime == "random_window" or spec.order_seed is None


class EpochOrder(Sampler[int]):
    """Items one process reads in one epoch, as a pure function of ``(seed, epoch)``.

    The order is ``torch.utils.data.DistributedSampler``'s (``drop_last=False``): ``randperm(n)``
    from a generator seeded with ``seed + epoch`` (or ``range(n)`` without shuffling), padded with
    its own head to a multiple of ``world_size``, of which process ``rank`` reads every
    ``world_size``-th entry. One process therefore reads, per optimizer step, the same SET of items
    as ``world_size`` processes do together. ``epoch`` and ``start`` (items already read in this
    epoch, for a resume) are plain attributes set by the loop: there is deliberately no
    ``set_epoch`` method, which Fabric's loader would call with its own iteration count.
    """

    def __init__(self, size: int, *, shuffle: bool, seed: int, rank: int, world_size: int) -> None:
        self.size, self.shuffle, self.seed = size, shuffle, seed
        self.rank, self.world_size = rank, world_size
        self.epoch = 0
        self.start = 0

    def indices(self) -> list[int]:
        """The whole list this process reads in ``self.epoch``."""
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.size, generator=generator).tolist()
        else:
            order = list(range(self.size))
        total = -(-self.size // self.world_size) * self.world_size
        while len(order) < total:
            order += order[: total - len(order)]
        return order[self.rank : total : self.world_size]

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices()[self.start :])

    def __len__(self) -> int:
        # `start` may pass the end when the epoch closed on a partial batch.
        return max(0, -(-self.size // self.world_size) - self.start)


# --------------------------------------------------------------------------- loop helpers
def autocast_factory(precision: str, device: torch.device) -> Callable[[], ContextManager]:
    """Context manager around every ``training_step`` call."""
    if precision == "bf16-mixed":
        # What the Lightning Trainer the paper models were trained with does for "bf16-mixed".
        return lambda: torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False)
    return nullcontext


def optimized_parameters(optimizers: Sequence[torch.optim.Optimizer]) -> list[Tensor]:
    """Every tensor the optimizers update, in group order (what the gradient clip acts on)."""
    return [p for opt in optimizers for group in opt.param_groups for p in group["params"]]


def gradient_norm(params: Sequence[Tensor], clip: Optional[float], needed: bool) -> Optional[float]:
    """Clip the gradients to ``clip`` and return their UNCLIPPED global L2 norm when ``needed``."""
    if clip is not None:
        norm = torch.nn.utils.clip_grad_norm_(params, float(clip), error_if_nonfinite=False)
    elif needed:
        norm = torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None])
    else:
        return None
    return float(norm) if needed else None


def write_resume(
    path: Path,
    cfg: Mapping[str, Any],
    model: WorldModel,
    optimizers: Sequence[torch.optim.Optimizer],
    *,
    step: int,
    epoch: int,
    consumed: int,
) -> None:
    """``<out>/last.pt``: what a resumed run needs (plain containers; ``weights_only`` loadable)."""
    payload = {
        "format": RESUME_FORMAT,
        "config": cfg,
        "step": step,
        "epoch": epoch,
        "consumed": consumed,
        "state_dict": model.training_state(),
        "optimizers": [opt.state_dict() for opt in optimizers],
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """What a run folder belongs to: method, dataset (its folder may move), model, data, seed."""
    ident = {key: cfg[key] for key in RUN_IDENTITY}
    ident["dataset"] = {k: v for k, v in cfg["dataset"].items() if k != "root"}
    ident["seed"] = cfg["train"]["seed"]
    return ident


def read_resume(path: Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Read ``<out>/last.pt``; refuse another run's folder, warn about other changed settings."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != RESUME_FORMAT:
        raise ValueError(f"{path} is not a resume file of this script")
    mine, theirs = identity(cfg), identity(state["config"])
    other = sorted(k for k in mine if mine[k] != theirs[k])
    if other:
        raise SystemExit(
            f"{path.parent} holds another training (it differs in {other}): pass a new --out"
        )
    changed = sorted(
        k for k in set(cfg) | set(state["config"]) if cfg.get(k) != state["config"].get(k)
    )
    if changed:
        log.warning("resuming %s with a configuration that differs in %s", path, changed)
    return state


@torch.no_grad()
def validate(
    model: WorldModel, loader: Any, autocast: Callable[[], ContextManager], reduction: str
) -> dict[str, float]:
    """Losses of the validation items, averaged over clips or over batches. Weights unchanged."""
    was_training = model.training
    model.eval()
    sums: dict[str, float] = {}
    weight = 0
    for batch in loader:
        with autocast():
            loss, logs = model.training_step(batch)
        w = int(batch["actions"].shape[0]) if reduction == "clip" else 1
        for key, value in {"loss": loss, **logs}.items():
            sums[key] = sums.get(key, 0.0) + float(value) * w
        weight += w
    model.train(was_training)
    return {key: value / weight for key, value in sums.items()}


class CsvLog:
    """Append rows to a CSV file whose columns are fixed by its first row."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.writer: Optional[csv.DictWriter] = None
        self.file: Any = None

    def write(self, row: Mapping[str, Any]) -> None:
        """Append ``row`` (and the header first, for a new file) and flush."""
        if self.writer is None:
            fresh = not self.path.exists()
            self.file = open(self.path, "a", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            if fresh:
                self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()


def describe(model: WorldModel, optimizers: Sequence[torch.optim.Optimizer]) -> None:
    """Log the parameter counts and the optimizer groups."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    log.info(
        "trainable parameters %s in %d tensors, frozen %s",
        f"{sum(p.numel() for p in trainable):,}",
        len(trainable),
        f"{frozen:,}",
    )
    for i, opt in enumerate(optimizers):
        for j, group in enumerate(opt.param_groups):
            log.info(
                "optimizer %d group %d: %s, %d tensors, lr %g, weight decay %g",
                i,
                j,
                type(opt).__name__,
                len(group["params"]),
                group["lr"],
                group["weight_decay"],
            )


# --------------------------------------------------------------------------- the loop
def train(cfg: dict[str, Any], out: Path) -> Path:
    """Run (or resume) the training of ``cfg`` into ``out``; return the last checkpoint."""
    check_config(cfg)
    t = cfg["train"]
    resume_path = out / "last.pt"
    resumed = read_resume(resume_path, cfg) if resume_path.exists() else None
    if resumed is not None and resumed["step"] >= t["total_steps"]:
        final = out / "checkpoints" / f"step_{resumed['step']:07d}.pt"
        if final.is_file():
            log.info("%s already reached step %d: nothing to do", out, resumed["step"])
            return final
    torch.set_float32_matmul_precision(t["matmul_precision"])
    # precision="32-true" ON PURPOSE: under DDP, Fabric's "bf16-mixed" plugin casts every floating
    # tensor of the batch to bf16 before `training_step`, poses included (1437.27 -> 1440.0).
    # Mixed precision is the explicit autocast of `autocast_factory` instead.
    fabric = Fabric(
        accelerator=t["accelerator"],
        devices=t["devices"],
        strategy="ddp" if t["devices"] > 1 else "auto",
        precision="32-true",
    )
    fabric.launch()
    if not fabric.is_global_zero:
        logging.getLogger().setLevel(logging.WARNING)
    fabric.seed_everything(t["seed"], workers=True)
    per_device = t["per_device_batch_size"]
    accumulate = accumulation(t["batch_size"], per_device, fabric.world_size)
    validating = t["val_every_steps"] > 0 or t["val_every_epoch"]

    spec = DataSpec.from_config(cfg["data"])
    shuffled = is_shuffled(spec)
    stats = training_stats(cfg["dataset"], spec)
    model = build_method(cfg, stats)
    if not isinstance(model, WorldModel):
        raise TypeError(f"{cfg['method']} is not a world model: use train_policy.py")
    if model.data != spec:
        raise ValueError(f"{cfg['method']}: its data spec differs from the `data:` block")
    # A method that must compute some inputs on the CPU, in the data workers, says so here.
    sample_fn = model.sample_fn
    train_set = build_dataset(cfg["dataset"], spec, "train", sample_fn=sample_fn)
    val_set = None
    if validating and fabric.is_global_zero:
        val_set = build_dataset(cfg["dataset"], spec, "val", sample_fn=sample_fn)

    optimizers = model.configure_optimizers(cfg)
    base_lrs = base_learning_rates(optimizers)
    if resumed is not None:
        model.load_training_state(resumed["state_dict"])
    describe(model, optimizers)
    wrapped, *fabric_optimizers = fabric.setup(model, *optimizers)
    if resumed is not None:
        for opt, opt_state in zip(fabric_optimizers, resumed["optimizers"], strict=True):
            opt.load_state_dict(opt_state)
    step, epoch, consumed = (
        (resumed["step"], resumed["epoch"], resumed["consumed"])
        if resumed is not None
        else (0, 0, 0)
    )

    sampler = EpochOrder(
        len(train_set),
        shuffle=shuffled,
        seed=t["seed"],
        rank=fabric.global_rank,
        world_size=fabric.world_size,
    )
    # The loop's own sampler replaces Fabric's DistributedSampler (see EpochOrder).
    train_loader = fabric.setup_dataloaders(
        build_dataloader(
            train_set,
            batch_size=per_device,
            num_workers=t["num_workers"],
            sampler=sampler,
            drop_last=shuffled,
        ),
        use_distributed_sampler=False,
    )
    val_loader = None
    if val_set is not None:
        val_loader = fabric.setup_dataloaders(
            build_dataloader(val_set, batch_size=per_device, num_workers=t["num_workers"]),
            use_distributed_sampler=False,
        )
    steps_per_epoch = len(train_loader) // accumulate
    if steps_per_epoch == 0:
        raise ValueError(
            f"the {len(train_set)} training items do not fill one optimizer step of "
            f"{t['batch_size']} items: lower train.batch_size and train.per_device_batch_size"
        )
    log.info(
        "effective batch %d = %d devices x %d per device x accumulate %d; %d optimizer steps per "
        "epoch; %s",
        t["batch_size"],
        fabric.world_size,
        per_device,
        accumulate,
        steps_per_epoch,
        f"resumed at step {step}" if resumed else "fresh start",
    )

    checkpoint_dir = out / "checkpoints"
    if fabric.is_global_zero:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(cfg), out / "config.yaml")
    train_log, val_log = CsvLog(out / "train.csv"), CsvLog(out / "val.csv")
    autocast = autocast_factory(t["precision"], fabric.device)
    params = optimized_parameters(fabric_optimizers)
    clip = cfg["optim"]["grad_clip_norm"]
    save_steps = {int(s) for s in t["save_steps"]}
    last_validated = -1

    def run_validation() -> None:
        nonlocal last_validated
        if fabric.is_global_zero:
            values = validate(model, val_loader, autocast, t["val_reduction"])
            val_log.write({"step": step, "epoch": epoch, **values})
            log.info(
                "validation at step %d: %s",
                step,
                "  ".join(f"{k} {v:.6f}" for k, v in values.items()),
            )
        last_validated = step
        fabric.barrier()

    def save(checkpoint: bool) -> None:
        """Write the resume file and, when ``checkpoint``, the release checkpoint of this step."""
        if fabric.is_global_zero:
            if checkpoint:
                path = save_checkpoint(
                    checkpoint_dir / f"step_{step:07d}.pt",
                    model,
                    step=step,
                    source={"script": "train_world_model.py", "epoch": epoch},
                )
                log.info("saved %s", path)
            write_resume(
                resume_path, cfg, model, optimizers, step=step, epoch=epoch, consumed=consumed
            )
        fabric.barrier()

    set_lr(fabric_optimizers, base_lrs, schedule_factor(step, cfg["schedule"]))
    wrapped.train()
    tick, ticked = time.perf_counter(), step
    while step < t["total_steps"]:
        sampler.epoch, sampler.start = epoch, consumed * per_device
        # A partial accumulation window left at the end of the previous epoch is dropped.
        for opt in fabric_optimizers:
            opt.zero_grad(set_to_none=True)
        window: list[dict[str, Tensor]] = []
        for batch in train_loader:
            consumed += 1
            stepping = len(window) + 1 == accumulate
            with fabric.no_backward_sync(wrapped, enabled=not stepping):
                with autocast():
                    loss, logs = wrapped.training_step(batch)
                fabric.backward(loss / accumulate)
            window.append({"loss": loss.detach(), **logs})
            if not stepping:
                continue

            g = step  # the update about to be made
            logging_now = g == 0 or (g + 1) % t["log_every_steps"] == 0
            norm = gradient_norm(params, clip, logging_now)
            lr_used = fabric_optimizers[0].param_groups[0]["lr"]
            for opt in fabric_optimizers:
                opt.step()
                opt.zero_grad(set_to_none=True)
            model.on_after_optimizer_step()
            step += 1
            set_lr(fabric_optimizers, base_lrs, schedule_factor(step, cfg["schedule"]))

            if logging_now and fabric.is_global_zero:
                now = time.perf_counter()
                row = {"step": g, "epoch": epoch, "lr": lr_used}
                row.update(
                    {
                        k: float(
                            torch.stack([torch.as_tensor(w[k]).float() for w in window]).mean()
                        )
                        for k in window[0]
                    }
                )
                row.update({"grad_norm": norm, "seconds_per_step": (now - tick) / (step - ticked)})
                tick, ticked = now, step
                train_log.write(row)
                log.info(
                    "step %d  %s",
                    g,
                    "  ".join(
                        f"{k} {v:.6g}"
                        for k, v in row.items()
                        if k not in ("step", "epoch") and v is not None
                    ),
                )
            window = []
            if step == t["total_steps"]:
                break
            if every(step, t["val_every_steps"]):
                run_validation()
            checkpoint = step in save_steps
            if checkpoint or every(step, t["resume_every_steps"]):
                save(checkpoint)
        else:  # the loader is exhausted: end of the epoch
            epoch, consumed = epoch + 1, 0
            if t["val_every_epoch"]:
                run_validation()

    if validating and last_validated != step:
        run_validation()
    save(checkpoint=True)
    return checkpoint_dir / f"step_{step:07d}.pt"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """``--method``, ``--dataset``, ``--out`` and ``key=value`` overrides, in any order."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--method", required=True, help="configs/methods/<name>.yaml or a path")
    parser.add_argument("--dataset", required=True, help="configs/data/<name>.yaml or a path")
    parser.add_argument(
        "--out", type=Path, help="run folder (default runs/<method>_<dataset>_s<seed>)"
    )
    parser.add_argument("overrides", nargs="*", help="key=value overrides of the configuration")
    # Intermixed: overrides may come before and after --out, as in the README commands.
    return parser.parse_intermixed_args(argv)


def default_out(method: str, cfg: Mapping[str, Any]) -> Path:
    """``runs/<method>_<dataset>_s<seed>``: one folder per recipe, dataset and seed."""
    return Path("runs") / f"{Path(method).stem}_{cfg['dataset']['name']}_s{cfg['train']['seed']}"


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    cfg = load_run_config(args.method, args.dataset, args.overrides)
    crop = "frame_transform" in cfg["data"] and cfg["data"]["frame_transform"] == "unit_resize_crop"
    if crop and cfg["dataset"]["view"] == "bev":
        raise SystemExit(
            "the centre crop cuts the top-down map: the paper's top-down DINO-WM and TS take "
            "data.frame_transform=unit_square_resize"
        )
    out = args.out if args.out is not None else default_out(args.method, cfg)
    path = train(cfg, out)
    log.info("done: %s", path)


if __name__ == "__main__":
    main()
