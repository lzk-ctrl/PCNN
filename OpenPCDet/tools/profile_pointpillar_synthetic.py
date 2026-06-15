import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


class SyntheticDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, num_samples, num_points, seed, logger=None):
        super().__init__(
            dataset_cfg=dataset_cfg,
            class_names=class_names,
            training=False,
            root_path=Path("."),
            logger=logger,
        )
        self.num_samples = num_samples
        self.num_points = num_points
        self.rng = np.random.default_rng(seed)
        self.samples = [self._make_points() for _ in range(num_samples)]

    def _make_points(self):
        point_cloud_range = np.asarray(self.dataset_cfg.POINT_CLOUD_RANGE, dtype=np.float32)
        xyz_min = point_cloud_range[:3]
        xyz_max = point_cloud_range[3:]
        xyz = self.rng.uniform(xyz_min, xyz_max, size=(self.num_points, 3)).astype(np.float32)
        intensity = self.rng.uniform(0.0, 1.0, size=(self.num_points, 1)).astype(np.float32)
        return np.concatenate([xyz, intensity], axis=1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        return self.prepare_data(
            data_dict={
                "points": self.samples[index % self.num_samples],
                "frame_id": index,
            }
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Profile PointPillars on synthetic point clouds.")
    parser.add_argument("--cfg_file", default="cfgs/kitti_models/pointpillar.yaml")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--num_points", type=int, default=120000)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--score_thresh", type=float, default=None)
    return parser.parse_args()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.cfg_file)
    if not cfg_path.is_absolute():
        if cfg_path.exists():
            cfg_path = cfg_path.resolve()
        elif (script_dir / cfg_path).exists():
            cfg_path = script_dir / cfg_path
        elif len(cfg_path.parts) > 1 and cfg_path.parts[0] == "tools" and (script_dir / Path(*cfg_path.parts[1:])).exists():
            cfg_path = script_dir / Path(*cfg_path.parts[1:])
    os.chdir(script_dir)
    cfg_from_yaml_file(str(cfg_path), cfg)
    if args.score_thresh is not None:
        cfg.MODEL.POST_PROCESSING.SCORE_THRESH = args.score_thresh
    logger = common_utils.create_logger()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This profiler is intended for CUDA devices.")
    torch.cuda.set_device(device)

    dataset = SyntheticDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        num_samples=args.num_samples,
        num_points=args.num_points,
        seed=args.seed,
        logger=logger,
    )
    prepared_batches = [dataset.collate_batch([dataset[i]]) for i in range(len(dataset))]

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    if args.ckpt:
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    else:
        logger.info("No checkpoint was provided; using randomly initialized weights.")
    model.cuda()
    model.eval()

    def run_one(step_idx):
        batch = {k: v for k, v in prepared_batches[step_idx % len(prepared_batches)].items()}
        load_data_to_gpu(batch)
        pred_dicts, _ = model(batch)
        return pred_dicts

    with torch.no_grad():
        for i in range(args.warmup):
            run_one(i)
        sync(device)

        latencies_ms = []
        torch.cuda.nvtx.range_push("pcnn_profile")
        try:
            for i in range(args.steps):
                torch.cuda.nvtx.range_push("pcnn_step")
                start = time.perf_counter()
                run_one(i)
                sync(device)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                torch.cuda.nvtx.range_pop()
                latencies_ms.append(elapsed_ms)
                print(f"step={i} latency_ms={elapsed_ms:.3f}", flush=True)
        finally:
            torch.cuda.nvtx.range_pop()

    arr = np.asarray(latencies_ms, dtype=np.float64)
    print(
        "summary "
        f"steps={args.steps} "
        f"mean_ms={arr.mean():.3f} "
        f"p50_ms={np.percentile(arr, 50):.3f} "
        f"p90_ms={np.percentile(arr, 90):.3f} "
        f"p99_ms={np.percentile(arr, 99):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
