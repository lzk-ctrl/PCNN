import argparse
import os
import signal
import sys
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def pin_visible_gpu_before_torch_import():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--physical_gpu", default="0")
    args, _ = parser.parse_known_args()
    if args.physical_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.physical_gpu


pin_visible_gpu_before_torch_import()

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
    parser = argparse.ArgumentParser(
        description="Run PointPillars continuously on synthetic point clouds."
    )
    parser.add_argument("--cfg_file", default="cfgs/kitti_models/pointpillar.yaml")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument(
        "--physical_gpu",
        default="0",
        help="Physical GPU id exported as CUDA_VISIBLE_DEVICES before torch is imported.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--num_points", type=int, default=120000)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=0, help="0 means run until interrupted.")
    parser.add_argument("--duration_sec", type=float, default=0.0, help="0 means run until interrupted.")
    parser.add_argument("--target_hz", type=float, default=10.0, help="0 means run as fast as possible.")
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--score_thresh", type=float, default=0.5)
    return parser.parse_args()


def resolve_cfg_path(cfg_file):
    cfg_path = Path(cfg_file)
    if cfg_path.is_absolute():
        return cfg_path

    candidates = [
        Path.cwd() / cfg_path,
        SCRIPT_DIR / cfg_path,
        ROOT_DIR / cfg_path,
    ]
    if len(cfg_path.parts) > 1 and cfg_path.parts[0] == "tools":
        candidates.append(ROOT_DIR / cfg_path)
        candidates.append(SCRIPT_DIR / Path(*cfg_path.parts[1:]))

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (SCRIPT_DIR / cfg_path).resolve()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def should_stop(step, start_time, max_steps, duration_sec):
    if max_steps > 0 and step >= max_steps:
        return True
    if duration_sec > 0.0 and (time.perf_counter() - start_time) >= duration_sec:
        return True
    return False


def summarize(prefix, latencies_ms, total_steps):
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return
    print(
        f"{prefix} "
        f"steps={total_steps} "
        f"window={arr.size} "
        f"mean_ms={arr.mean():.3f} "
        f"p50_ms={np.percentile(arr, 50):.3f} "
        f"p90_ms={np.percentile(arr, 90):.3f} "
        f"p99_ms={np.percentile(arr, 99):.3f}",
        flush=True,
    )


def main():
    args = parse_args()
    cfg_path = resolve_cfg_path(args.cfg_file)
    os.chdir(SCRIPT_DIR)

    cfg_from_yaml_file(str(cfg_path), cfg)
    if args.score_thresh is not None:
        cfg.MODEL.POST_PROCESSING.SCORE_THRESH = args.score_thresh
    logger = common_utils.create_logger()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This load generator is intended for CUDA devices.")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    logger.info(f"CUDA_VISIBLE_DEVICES={visible!r}, torch device={device}")
    logger.info(f"CUDA device name: {torch.cuda.get_device_name(device)}")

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

    stop_requested = False

    def request_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"received signal={signum}; stopping after current step", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    all_latencies_ms = []
    window_latencies_ms = []
    step = 0
    start_time = time.perf_counter()

    with torch.no_grad():
        logger.info(f"Warmup steps: {args.warmup}")
        for i in range(args.warmup):
            run_one(i)
        sync(device)

        if args.target_hz > 0.0:
            logger.info(f"Starting continuous PointPillars load at target_hz={args.target_hz}. Stop with Ctrl+C.")
        else:
            logger.info("Starting continuous PointPillars load as fast as possible. Stop with Ctrl+C.")
        torch.cuda.nvtx.range_push("pcnn_continuous_load")
        try:
            while not stop_requested and not should_stop(
                step, start_time, args.max_steps, args.duration_sec
            ):
                step_start = time.perf_counter()
                torch.cuda.nvtx.range_push("pcnn_step")
                try:
                    run_one(step)
                    sync(device)
                finally:
                    torch.cuda.nvtx.range_pop()

                elapsed_ms = (time.perf_counter() - step_start) * 1000.0
                all_latencies_ms.append(elapsed_ms)
                window_latencies_ms.append(elapsed_ms)
                step += 1

                if args.log_interval > 0 and step % args.log_interval == 0:
                    summarize("progress", window_latencies_ms, step)
                    window_latencies_ms.clear()

                if args.target_hz > 0.0:
                    period_sec = 1.0 / args.target_hz
                    sleep_sec = period_sec - (time.perf_counter() - step_start)
                    if sleep_sec > 0.0:
                        time.sleep(sleep_sec)
        finally:
            torch.cuda.nvtx.range_pop()

    summarize("summary", all_latencies_ms, step)


if __name__ == "__main__":
    main()
