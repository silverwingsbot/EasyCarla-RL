#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect, clean, and validate EasyCarla-RL transitions in HDF5 format.

Use a dedicated CARLA server. Collection reloads the map and resets actors.
Run these examples from the repository root.

    python collect_hdf5.py --episodes 2 --max-steps 100 --output smoke.hdf5
    python collect_hdf5.py --episodes 100 --policy mixed --output train.hdf5
    python collect_hdf5.py --clean-only offline_dataset.hdf5 --output cleaned.hdf5
    python collect_hdf5.py --check train.hdf5

The output path names the cleaned training file. Collection also saves
complete episodes to *_raw.hdf5. Each cleaning pass writes *_report.json.
Offline cleaning and validation require only NumPy and h5py.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time
import uuid

import numpy as np

try:
    import h5py
except ImportError as exc:
    raise SystemExit(f"Could not import h5py ({exc}). Run 'python -m pip install h5py==3.11.0'.")


PARTS = (
    ("ego_state", 9),
    ("lane_info", 2),
    ("lidar", 240),
    ("nearby_vehicles", 20),
    ("waypoints", 36),
)
SCHEMA = {
    "observations": (np.float32, (307,)),
    "next_observations": (np.float32, (307,)),
    "actions": (np.float32, (3,)),
    "rewards": (np.float32, ()),
    "costs": (np.float32, ()),
    "done": (np.bool_, ()),
    "info/is_collision": (np.bool_, ()),
    "info/is_off_road": (np.bool_, ()),
}


class BadEpisode(Exception):
    """Discard the current episode and retry after a sensor or control failure."""


def flatten_obs(obs):
    """Concatenate the five observation fields in the published dataset order."""
    parts = []
    for key, size in PARTS:
        arr = np.asarray(obs[key], dtype=np.float32).reshape(-1)
        if arr.size != size:
            raise ValueError(f"{key} requires {size} values, got {arr.size}")
        parts.append(arr)
    return np.concatenate(parts)


def params(args):
    return dict(
        number_of_vehicles=args.vehicles,
        number_of_walkers=0,
        dt=0.1,
        ego_vehicle_filter="vehicle.tesla.model3",
        surrounding_vehicle_spawned_randomly=not args.fixed_vehicles,
        port=args.port,
        town=args.town,
        max_time_episode=args.max_steps,
        max_waypoints=12,
        visualize_waypoints=False,
        desired_speed=8,
        max_ego_spawn_times=200,
        view_mode="top",
        traffic=args.traffic,
        lidar_max_range=50.0,
        max_nearby_vehicles=5,
    )


def make_env(config):
    """Load CARLA lazily so offline operations work without the simulator."""
    import carla
    from easycarla.envs import CarlaEnv

    class CaptureEnv(CarlaEnv):
        # Register the newly spawned ego vehicle before the last tick of reset().
        def _set_synchronous_mode(self, synchronous=True):
            if not synchronous:
                self.tm.set_synchronous_mode(False)
            super()._set_synchronous_mode(synchronous)
            if synchronous:
                self.tm.set_synchronous_mode(True)
                if self.use_tm:
                    self.ego.set_autopilot(True, 8000)

        def _get_obs(self):
            # Wait for the asynchronous LiDAR callback without advancing the world.
            frame = self.world.get_snapshot().frame
            if frame == self.cached_frame:
                return self.cached_obs  # _terminal() also reads lane information.
            deadline = time.monotonic() + 3.0
            while getattr(self.lidar_data, "frame", None) != frame:
                if time.monotonic() > deadline:
                    raise BadEpisode(f"Timed out waiting for LiDAR frame {frame}")
                time.sleep(0.001)
            self.cached_obs = super()._get_obs()
            self.cached_frame = frame
            return self.cached_obs

        def step(self, action):
            # A None command leaves the Traffic Manager in control for this frame.
            # Wait for manual commands to reach the server before advancing one tick.
            if action is not None:
                throttle, steer, brake = map(float, action)
                command = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
                batch = [carla.command.ApplyVehicleControl(self.ego.id, command)]
                result = self.client.apply_batch_sync(batch, False)[0]
                if result.error:
                    raise BadEpisode(result.error)
            # Keep CarlaEnv.step's observation, termination, reward and cost order.
            self.world.tick()
            self.time_step += 1
            self.total_step += 1
            obs = self._get_obs()
            done = self._terminal()
            reward = self._get_reward(obs, done)
            cost = self._get_cost(obs)
            info = {"is_collision": self._is_collision, "is_off_road": self._is_off_road}
            return obs, reward, cost, done, info

        def release_episode(self):
            # Unregister vehicles before destroying them while the world is paused.
            actors = []
            for sensor in (self.collision_sensor, self.lidar_sensor):
                if sensor is not None:
                    sensor.stop()
                    actors.append(sensor)
            for vehicle in [getattr(self, "ego", None), *getattr(self, "spawned_vehicles", [])]:
                if vehicle is not None:
                    vehicle.set_autopilot(False, 8000)
                    actors.append(vehicle)
            if actors:
                batch = [carla.command.DestroyActor(a.id) for a in actors]
                for result in self.client.apply_batch_sync(batch, False):
                    if result.error:
                        print(f"Warning while removing actor: {result.error}", file=sys.stderr)
            self.ego = self.collision_sensor = self.lidar_sensor = None
            self.spawned_vehicles = []

        def reset(self):
            # Route recursive spawn retries in CarlaEnv.reset to the bounded retry loop.
            if getattr(self, "_resetting", False):
                raise BadEpisode(
                    "Failed to spawn the ego vehicle. Check the map or reduce --vehicles."
                )
            self._resetting = True
            try:
                self.release_episode()
                return super().reset()
            finally:
                self._resetting = False

        def close(self):
            try:
                self.release_episode()
                if self.traffic == "off":
                    for light in self.world.get_actors().filter("traffic.traffic_light*"):
                        light.freeze(False)
            finally:
                self.tm.set_synchronous_mode(False)
                self.world.apply_settings(self.initial_settings)

    env = CaptureEnv(config)
    if config["number_of_vehicles"] >= len(env.vehicle_spawn_points):
        raise ValueError("Reduce --vehicles to leave a spawn point for the ego vehicle.")
    env.initial_settings = env.world.get_settings()
    env.client = carla.Client("localhost", config["port"])
    env.client.set_timeout(10.0)
    env.tm = env.client.get_trafficmanager(8000)  # Same port as background vehicles.
    return env


def choose_action(policy, ratio, step, rng):
    """Return a policy name and command. None selects the Traffic Manager."""
    if policy == "expert" or (policy == "mixed" and rng.random() < ratio):
        return "expert", None
    if policy == "legacy-mixed":
        p = rng.random()
        if p < 0.4:
            return "expert", None
        if p < 0.7:
            return "simple", (0.8, 0.3 * np.sin(step / 20.0), 0.0)
    return "random", (rng.uniform(0, 1), rng.uniform(-0.6, 0.6), rng.uniform(0, 0.3))


def collect_episode(env, policy, ratio, seed):
    """Buffer one complete episode and count the selected controls."""
    rng = random.Random(seed)
    random.seed(seed)  # EasyCarla uses the global RNG for spawn points and vehicles.
    np.random.seed(seed)
    env.use_tm = policy in ("expert", "legacy-mixed") or (policy == "mixed" and ratio > 0)
    env.cached_frame = env.lidar_data = None
    obs = flatten_obs(env.reset())
    data = {
        k: np.empty((env.max_time_episode,) + shape, dtype=dtype)
        for k, (dtype, shape) in SCHEMA.items()
    }
    counts = dict(expert=0, simple=0, random=0)
    for i in range(env.max_time_episode):
        source, command = choose_action(policy, ratio, env.time_step, rng)
        next_obs, reward, cost, done, info = env.step(command)
        # Read the control that CARLA actually applied during the completed tick.
        control = env.ego.get_control()
        action = np.array([control.throttle, control.steer, control.brake], dtype=np.float32)
        # Keep nonfinite measurements in the raw file for the cleaning pass.
        if (
            command is not None
            and np.isfinite(action).all()
            and not np.allclose(action, command, atol=1e-5, rtol=0)
        ):
            raise BadEpisode(f"Control mismatch at step {i+1}. Requested {command}, got {action}.")
        counts[source] += 1
        data["observations"][i] = obs
        obs = flatten_obs(next_obs)
        data["next_observations"][i] = obs  # Keep the actual successor even on the last step.
        data["actions"][i] = action
        data["rewards"][i] = reward
        data["costs"][i] = cost
        data["done"][i] = done
        data["info/is_collision"][i] = info["is_collision"]
        data["info/is_off_road"][i] = info["is_off_road"]
        if done:
            return {k: v[: i + 1] for k, v in data.items()}, counts
    raise RuntimeError("Reached the step limit without done=True. Check your EasyCarla version.")


def prepare_file(f, args, config):
    """Initialize a raw file or recover its last complete episode."""
    signature = json.dumps(
        dict(
            version=1,
            env=config,
            policy=args.policy,
            seed=args.seed,
            expert_first=args.expert_first,
            expert_ratio=args.expert_ratio,
        ),
        sort_keys=True,
    )
    if not args.resume:
        f.attrs["run_id"] = uuid.uuid4().hex
        f.attrs["easycarla_config"] = signature
        f.attrs["progress"] = json.dumps(dict(episodes=0, rows=0, expert=0, simple=0, random=0))
        f.create_group("info")
        for key, (dtype, tail) in SCHEMA.items():
            f.create_dataset(
                key,
                shape=(0,) + tail,
                maxshape=(None,) + tail,
                dtype=dtype,
                chunks=(256,) + tail,
                compression="lzf",
            )
    elif f.attrs.get("easycarla_config") != signature:
        raise ValueError(
            "Resume requires a raw file from this script with matching collection settings."
        )
    progress = json.loads(f.attrs["progress"])
    rows = progress["rows"]
    for key, (dtype, tail) in SCHEMA.items():
        ds = f[key]
        if ds.dtype != dtype or ds.shape[1:] != tail or len(ds) < rows:
            raise ValueError(f"Dataset {key} does not match the saved progress.")
    if (rows and not f["done"][rows - 1]) or f["done"][:rows].sum() != progress["episodes"]:
        raise ValueError("Episode boundaries do not match the saved progress.")
    # Discard any uncommitted rows left by an interrupted append.
    for key in SCHEMA:
        if len(f[key]) > rows:
            f[key].resize(rows, axis=0)
    return progress


def append_episode(f, progress, data, counts):
    """Flush every dataset before advancing the saved progress marker."""
    start = progress["rows"]
    stop = start + len(data["done"])
    for key, values in data.items():
        ds = f[key]
        ds.resize(stop, axis=0)
        ds[start:stop] = values
    f.flush()
    new = dict(progress, episodes=progress["episodes"] + 1, rows=stop)
    for key, n in counts.items():
        new[key] += n
    f.attrs.modify("progress", json.dumps(new))
    f.flush()
    return new


def collect(args, path):
    config = params(args)
    if path.exists() and not args.resume:
        raise FileExistsError(f"{path} already exists. Change --output or use --resume.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r+" if args.resume else "x") as f:
        progress = prepare_file(f, args, config)
        if progress["episodes"] >= args.episodes:
            print(f"Already collected {progress['episodes']} episodes. Skipping collection.")
            return
        print(
            f"Saving raw episodes to {path.resolve()}. Reloading {args.town} on a dedicated CARLA server.",
            flush=True,
        )
        env = make_env(config)
        try:
            while progress["episodes"] < args.episodes:
                idx = progress["episodes"]
                policy = "expert" if idx < args.expert_first else args.policy
                for retry in range(4):
                    try:
                        seed = (args.seed + 4 * idx + retry) % (2**32)
                        data, counts = collect_episode(env, policy, args.expert_ratio, seed)
                        break
                    except BadEpisode as exc:
                        print(
                            f"Discarding episode {idx+1} (attempt {retry+1}/4). {exc}", flush=True
                        )
                        if retry == 3:
                            raise
                progress = append_episode(f, progress, data, counts)
                print(
                    f"[{idx+1}/{args.episodes}] {policy} steps={len(data['done'])} "
                    f"reward={data['rewards'].sum():.2f} cost={data['costs'].sum():.2f} "
                    f"total={progress['rows']} {counts}",
                    flush=True,
                )
        finally:
            env.close()


def scan(src, dst=None, block_size=8192):
    """Scan in blocks with one row of lookahead to detect gaps across block boundaries."""
    for key in SCHEMA:
        if key not in src or not isinstance(src[key], h5py.Dataset):
            raise ValueError(f"Missing HDF5 dataset {key}")
    if src["done"].ndim != 1 or not len(src["done"]):
        raise ValueError("Expected a nonempty, one-dimensional done array.")
    rows = len(src["done"])
    for key, (dtype, tail) in SCHEMA.items():
        ds = src[key]
        if ds.shape != (rows,) + tail or ds.dtype.kind not in "buif":
            raise ValueError(f"Invalid shape or dtype for {key}. Found {ds.shape} {ds.dtype}.")
        if dst is not None:
            dst.create_dataset(
                key, shape=(0,) + tail, maxshape=(None,) + tail, chunks=(512,) + tail, dtype=dtype
            )
    if "progress" in src.attrs:
        progress = json.loads(src.attrs["progress"])
        if progress["rows"] != rows:
            raise ValueError(
                "Incomplete raw file. Use --resume with the original collection settings."
            )
    stats = dict(
        input_rows=rows,
        input_done=0,
        kept_rows=0,
        removed_rows=0,
        output_done=0,
        added_done=0,
        removed_done=0,
        reasons={},
        removed_input_indices_sample=[],
        added_done_output_indices_sample=[],
    )
    datasets = {k: src[k] for k in SCHEMA}
    for start in range(0, rows, block_size):
        end = min(start + block_size, rows)
        n = end - start
        data = {k: ds[start : end + 1] for k, ds in datasets.items()}
        invalid = np.zeros(len(data["done"]), dtype=bool)

        def mark(reason, mask):
            invalid[:] |= mask
            totals = stats["reasons"]
            totals[reason] = totals.get(reason, 0) + int(mask[:n].sum())

        for key, (dtype, _) in SCHEMA.items():
            arr = data[key]
            if dtype == np.bool_:
                # Validate flags before casting because bool(np.nan) is True.
                mark(key + "_invalid_flag", (arr != 0) & (arr != 1))
                data[key] = arr == 1
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    arr = data[key] = arr.astype(np.float32, copy=False)
                mark(key + "_nonfinite", ~np.isfinite(arr).reshape(len(arr), -1).all(1))
        obs, nxt, act = data["observations"], data["next_observations"], data["actions"]
        # Zero padding, idle controls, zero rewards and zero costs are valid.
        mark("observations_blank", (obs == 0).all(1))
        mark("next_observations_blank", (nxt == 0).all(1))
        mark(
            "actions_out_of_range",
            np.isfinite(act).all(1) & (((act < [0, -1, 0]) | (act > [1, 1, 1])).any(1)),
        )
        done = data["done"][:n] == 1
        keep = ~invalid[:n]
        # End the segment before a gap. Never join transitions across removed rows.
        connected = np.zeros(n, dtype=bool)
        pairs = len(obs) - 1
        connected[:pairs] = (~invalid[1:]) & (nxt[:pairs] == obs[1:]).all(1)
        extra = keep & ~done & ~connected
        new_done = (done | extra)[keep]
        offset = stats["kept_rows"]
        stop = offset + len(new_done)
        for name, indices in (
            ("removed_input_indices_sample", start + np.flatnonzero(~keep)),
            ("added_done_output_indices_sample", offset + np.flatnonzero(extra[keep])),
        ):
            stats[name].extend(indices[: 100 - len(stats[name])].tolist())
        stats["input_done"] += int(done.sum())
        stats["removed_done"] += int((done & ~keep).sum())
        stats["added_done"] += int(extra.sum())
        stats["removed_rows"] += int((~keep).sum())
        stats["kept_rows"] = stop
        stats["output_done"] += int(new_done.sum())
        if dst is not None and stop > offset:
            for key, arr in data.items():
                ds = dst[key]
                ds.resize(stop, axis=0)
                ds[offset:stop] = new_done if key == "done" else arr[:n][keep]
        if end % (block_size * 32) == 0:
            print(f"Scanned {end:,}/{rows:,} rows", flush=True)
    return stats


def check(path):
    with h5py.File(path, "r") as f:
        stats = scan(f)
        for key, (dtype, _) in SCHEMA.items():
            if f[key].dtype != dtype:
                raise ValueError(
                    f"Unexpected dtype for {key}. Use --clean-only to convert the file."
                )
    print(
        f"Checked {stats['input_rows']:,} rows, done={stats['input_done']:,}, "
        f"invalid rows={stats['removed_rows']:,}, missing boundaries={stats['added_done']:,}"
    )
    if stats["removed_rows"] or stats["added_done"]:
        raise ValueError("Validation failed. Use --clean-only with a new output path.")
    return stats


def ensure_output_paths(source, output, report, resume):
    if not (output.exists() or report.exists()):
        return
    # Only --resume may replace derived files belonging to the same run.
    if resume and source.is_file():
        with h5py.File(source, "r") as f:
            run_id = f.attrs.get("run_id")
        if run_id:
            if output.exists():
                with h5py.File(output, "r") as f:
                    if f.attrs.get("cleaned_from_run") != run_id:
                        raise FileExistsError(f"Refusing to overwrite {output}")
            if (
                not report.exists()
                or json.loads(report.read_text(encoding="utf-8")).get("run_id") == run_id
            ):
                return
    raise FileExistsError(f"{output} or {report} already exists. Choose a new output path.")


def clean(source, output, report, resume=False):
    """Write a verified training file and a JSON report alongside it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cleaning {source} without modifying the source file.", flush=True)
    with TemporaryDirectory(dir=str(output.parent)) as tmp:
        training_file = Path(tmp) / "clean.hdf5"
        with h5py.File(source, "r") as src, h5py.File(training_file, "x") as dst:
            stats = scan(src, dst)
            if not stats["kept_rows"]:
                raise ValueError(
                    "No valid samples remain. Check the input file and sensor configuration."
                )
            stats.update(source=source.name, output=output.name, run_id=src.attrs.get("run_id", ""))
            if "easycarla_config" in src.attrs:
                stats["config"] = json.loads(src.attrs["easycarla_config"])
                dst.attrs["easycarla_config"] = src.attrs["easycarla_config"]
            if "progress" in src.attrs:
                stats["raw_progress"] = json.loads(src.attrs["progress"])
            dst.attrs["cleaned_from_run"] = stats["run_id"]
        # Validate the file on disk before publishing the cleaned dataset.
        checked = check(training_file)
        if (checked["input_rows"], checked["input_done"]) != (
            stats["kept_rows"],
            stats["output_done"],
        ):
            raise ValueError("The saved file does not match the cleaning statistics.")
        stats["verified"] = True
        tmp_report = Path(tmp) / "report.json"
        tmp_report.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        ensure_output_paths(source, output, report, resume)
        for src_path, dst_path in ((training_file, output), (tmp_report, report)):
            if resume and dst_path.exists():
                os.replace(src_path, dst_path)
            elif os.name == "nt":
                os.rename(src_path, dst_path)
            else:
                os.link(src_path, dst_path)
    print(
        f"Removed {stats['removed_rows']:,} rows, added {stats['added_done']:,} boundaries, "
        f"kept {stats['kept_rows']:,} rows."
    )
    print(f"Training file: {output.resolve()}\nCleaning report: {report.resolve()}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("easycarla_new.hdf5"),
        help="Cleaned training file (default: %(default)s)",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Target number of episodes, including completed ones (default: %(default)s)",
    )
    p.add_argument(
        "--max-steps", type=int, default=1000, help="Step limit per episode (default: %(default)s)"
    )
    p.add_argument(
        "--policy",
        choices=["mixed", "expert", "random", "legacy-mixed"],
        default="mixed",
        help="Per-step policy. mixed uses --expert-ratio. legacy-mixed samples expert, simple and random controls at 4:3:3.",
    )
    p.add_argument(
        "--expert-ratio",
        type=float,
        default=0.8,
        help="Probability of expert control for each mixed step (default: %(default)s)",
    )
    p.add_argument(
        "--expert-first",
        type=int,
        default=0,
        help="Use expert control for the first N episodes (default: %(default)s)",
    )
    p.add_argument("--town", default="Town03", help="CARLA map (default: %(default)s)")
    p.add_argument(
        "--port", type=int, default=2000, help="Local CARLA RPC port (default: %(default)s)"
    )
    p.add_argument(
        "--vehicles",
        type=int,
        default=100,
        help="Number of background vehicles (default: %(default)s)",
    )
    p.add_argument(
        "--fixed-vehicles",
        action="store_true",
        help="Use Tesla Model 3 vehicles for all background traffic",
    )
    p.add_argument(
        "--traffic",
        choices=["on", "off"],
        default="off",
        help="Run traffic lights normally (on) or freeze them on green (off, default)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Python and NumPy seed (default: %(default)s). CARLA can still vary.",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Continue the same raw file and refresh its training file and report",
    )
    mode.add_argument(
        "--check",
        type=Path,
        metavar="FILE",
        help="Validate a file offline without writing any data",
    )
    mode.add_argument(
        "--clean-only",
        type=Path,
        metavar="FILE",
        help="Clean an existing HDF5 file without starting CARLA",
    )
    args = p.parse_args()
    if args.check:
        check(args.check)
        return
    if args.episodes <= 0 or args.max_steps <= 0 or args.vehicles < 0 or not 0 < args.port < 65536:
        p.error(
            "Use positive episode and step counts, a nonnegative vehicle count and a port in 1..65535."
        )
    if not 0 <= args.expert_ratio <= 1 or not 0 <= args.expert_first <= args.episodes:
        p.error(
            "--expert-ratio must be in [0, 1] and --expert-first must be between 0 and --episodes."
        )
    output = args.output
    if output.suffix.lower() not in (".hdf5", ".h5"):
        p.error("--output must end in .hdf5 or .h5")
    raw = args.clean_only or output.with_name(output.stem + "_raw" + output.suffix)
    report = output.with_name(output.stem + "_report.json")
    ensure_output_paths(raw, output, report, args.resume)
    if not args.clean_only:
        collect(args, raw)
    clean(raw, output, report, args.resume)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(
            "Interrupted. To continue collection, repeat the command with --resume. For offline cleaning, rerun the command."
        )
    except (OSError, ValueError, RuntimeError, ImportError, BadEpisode) as exc:
        sys.exit(f"Error: {exc}")
