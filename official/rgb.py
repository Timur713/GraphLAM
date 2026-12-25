"""Run the original Stage I trainers with episode splits and resumable training."""

import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

mode, config, *resume = sys.argv[1:]
cfg = OmegaConf.load(config)
if mode == "train":
    from starVLA.training import train_stage1_ae as author
else:
    from starVLA.training import train_stage1_eval as author

batch_size = cfg.datasets.vla_data.per_device_batch_size
root = Path(cfg.run_root_dir) / cfg.run_id
start = int(Path(resume[0]).name.split("_")[-1]) if resume else 0


class VideoPairs(torch.utils.data.Dataset):
    """Index the author's mixture globally, independent of worker prefetch on restart."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return (cfg.trainer.max_train_steps - start) * batch_size

    def __getitem__(self, index):
        index += start * batch_size
        # The author samples the stride with random.randint.
        random.seed((cfg.seed << 32) + index)
        sample = self.dataset[index]
        return {"image": sample["image"], "lang": sample["lang"]}


def prepare_data(cfg, accelerator, output_dir):
    accelerator.dataloader_config.dispatch_batches = False
    if mode == "train":
        loader = author.build_dataloader(
            cfg, dataset_py="lerobot_datasets_lam", train=True
        )
        return torch.utils.data.DataLoader(
            VideoPairs(loader.dataset),
            batch_size=loader.batch_size,
            collate_fn=loader.collate_fn,
            num_workers=loader.num_workers,
            prefetch_factor=loader.prefetch_factor,
            pin_memory=True,
            generator=torch.Generator().manual_seed(cfg.seed),
        ), None

    # Both probe streams need adjacent frames and a single action. Use train
    # statistics for each suite before the author's transform is constructed.
    name = "lerobot_datasets_lam_eval"
    train = author.build_dataloader(cfg, dataset_py=name, train=True)
    data = cfg.datasets
    for stats in Path(data.vla_data.data_root_dir).glob(
        "libero_*/meta/stats_gr00t.json"
    ):
        dest = Path(data.vla_data_eval.data_root_dir) / stats.relative_to(
            data.vla_data.data_root_dir
        )
        shutil.copyfile(stats, dest)
    held = author.build_dataloader(cfg, dataset_py=name, train=False)
    # The mixture samples with replacement by index. Avoid restarting from
    # index zero when validation needs more draws than one nominal epoch.
    checks = cfg.trainer.max_train_steps // cfg.trainer.eval_interval
    batches = checks * (1 + cfg.trainer.get("latent_action_eval_steps", 50))
    held.batch_sampler.sampler = range(batches * held.batch_size)
    for left, right in zip(train.dataset.datasets, held.dataset.datasets, strict=True):
        assert left.dataset_name == right.dataset_name
        assert not set(left.trajectory_ids).intersection(right.trajectory_ids)
        assert left.lam_max_step == right.lam_max_step == 1
        assert (
            left.metadata.statistics.model_dump_json()
            == right.metadata.statistics.model_dump_json()
        )
    for tag, meta in train.dataset.merged_metadata.items():
        assert (
            meta.statistics.model_dump_json()
            == held.dataset.merged_metadata[tag].statistics.model_dump_json()
        )
    train.dataset.save_dataset_statistics(root / "dataset_statistics.json")
    return train, held


class Train(author.VLATrainer):
    def _create_data_iterators(self):
        self.accelerator.register_for_checkpointing(self.lr_scheduler)
        if resume:
            self.accelerator.load_state(resume[0])
            self.completed_steps = start
            assert self.lr_scheduler.last_epoch == start == self.model.global_steps
        self.vla_iter = iter(self.vla_train_dataloader)
        self.began = time.monotonic()

    def _log_metrics(self, metrics):
        if not math.isfinite(metrics["loss"]):
            raise FloatingPointError(metrics)
        if self.completed_steps % self.config.trainer.logging_frequency == 0:
            print(
                "RGB",
                self.completed_steps,
                metrics["loss"],
                self.lr_scheduler.get_last_lr()[0],
                round(time.monotonic() - self.began, 3),
                torch.cuda.max_memory_allocated(),
            )
        super()._log_metrics(metrics)

    def _save_checkpoint(self):
        n = self.completed_steps
        if (
            n in (1000, 2500, 5000)
            or n % 10000 == 0
            or n == cfg.trainer.max_train_steps
        ):
            super()._save_checkpoint()
        if n % 2500 and n != cfg.trainer.save_interval:
            return
        # Keep the last complete state until its replacement has been published.
        state = root / f"state_{n}"
        tmp = root / f"partial_{n}"
        self.accelerator.save_state(str(tmp))
        assert (tmp / "custom_checkpoint_0.pkl").is_file()
        assert (tmp / "random_states_0.pkl").is_file()
        assert any((tmp / "pytorch_model").glob("*optim_states.pt"))
        tmp.rename(state)
        for previous in root.glob("state_[0-9]*"):
            if previous != state and previous.name[6:].isdigit():
                shutil.rmtree(previous)
        print("RESUME", state, round(time.monotonic() - self.began, 3))

    def eval_latent_action(self, step_metrics):
        # Probes are fitted separately, once per selected checkpoint.
        return step_metrics

    def _finalize_training(self):
        if self.completed_steps % cfg.trainer.save_interval:
            super()._finalize_training()
        else:
            author.wandb.finish()


class Probe(author.VLATrainer):
    checking = False

    def _get_next_batch_eval(self):
        return (
            super()._get_next_batch_eval() if self.checking else self._get_next_batch()
        )

    def eval_action_model(self, step_metrics):
        self.checking = True
        return super().eval_action_model(step_metrics)

    def eval_latent_action(self, *args):
        assert self.checking
        metrics = super().eval_latent_action(*args)
        self.checking = False
        return metrics

    def _finalize_training(self):
        author.logger.info("Training complete. Frozen LAM was not saved again.")
        author.wandb.finish()


assert mode in ("train", "eval")
if mode == "train":
    assert not cfg.framework.lam.pretrained_weights and not cfg.trainer.is_resume
else:
    assert cfg.trainer.save_interval == cfg.trainer.eval_interval
author.set_seed(cfg.seed)
author.prepare_data = prepare_data
author.VLATrainer = Train if mode == "train" else Probe
author.main(cfg)
