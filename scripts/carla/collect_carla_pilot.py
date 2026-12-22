"""Small real CARLA 1.0 multi-camera pilot collector.

Creates 7 synchronized RGB views (6 ego cameras + high rear follow target),
plus target depth/semantic and per-frame object metadata.  It is a pilot
collector, not a full dataset pipeline yet.

Example (from repository root, with CARLA server on 127.0.0.1:2000):
    python scripts/carla/collect_carla_pilot.py --clip clip000 --weather ClearNoon
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LOCAL_CARLA = REPO_ROOT / ".local" / "carla_py"
DEFAULT_OUT = REPO_ROOT / "output" / "carla_pilot"
sys.path.insert(0, str(LOCAL_CARLA))
import carla  # noqa: E402

WIDTH, HEIGHT = 832, 480

# name: local x, y, z, yaw, pitch, fov
CAMERAS_SPEC = {
    "CAM_FRONT":       (0.90,  0.00, 1.55,    0.0, -3.0, 70.0),
    "CAM_FRONT_LEFT":  (0.45, -0.55, 1.50,  -55.0, -5.0, 78.0),
    "CAM_FRONT_RIGHT": (0.45,  0.55, 1.50,   55.0, -5.0, 78.0),
    "CAM_BACK_LEFT":   (-0.45, -0.55, 1.50, -140.0, -5.0, 78.0),
    "CAM_BACK_RIGHT":  (-0.45,  0.55, 1.50, 140.0, -5.0, 78.0),
    "CAM_BACK":        (-0.90, 0.00, 1.55,  180.0, -3.0, 70.0),
    "TARGET_FOLLOW":   (-6.50, 0.00, 3.20,    0.0, -12.0, 60.0),
}


def xyz(v):
    return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]


def pose(transform):
    return dict(location=xyz(transform.location),
                rotation=[round(float(transform.rotation.roll), 5),
                          round(float(transform.rotation.pitch), 5),
                          round(float(transform.rotation.yaw), 5)])


class Sink:
    def __init__(self, name):
        self.name = name
        self.frames = {}

    def __call__(self, data):
        self.frames[data.frame] = data


def wait_for(sinks, frame, timeout=180.0):
    end = time.perf_counter() + timeout
    while True:
        missing = [s.name for s in sinks if frame not in s.frames]
        if not missing:
            return
        if time.perf_counter() > end:
            raise TimeoutError(f"frame {frame}, missing {missing}")
        time.sleep(0.002)


def camera_bp(library, kind, fov):
    bp = library.find(kind)
    bp.set_attribute("image_size_x", str(WIDTH))
    bp.set_attribute("image_size_y", str(HEIGHT))
    bp.set_attribute("fov", str(fov))
    return bp


def actor_record(actor, ego=False):
    tr = actor.get_transform()
    vel = actor.get_velocity()
    rec = dict(id=actor.id, type_id=actor.type_id, role_name=actor.attributes.get("role_name", ""),
               ego=bool(ego), pose=pose(tr), velocity=xyz(vel),
               speed_mps=round(math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2), 4))
    if actor.type_id.startswith(("vehicle.", "walker.")):
        bb = actor.bounding_box
        rec["bbox_extent"] = xyz(bb.extent)
        rec["bbox_location"] = xyz(bb.location)
        rec["bbox_rotation"] = [float(bb.rotation.roll), float(bb.rotation.pitch), float(bb.rotation.yaw)]
    return rec


def cleanup(actors, tm_port=None):
    for actor in reversed(actors):
        try:
            actor.destroy()
        except Exception as exc:
            print("destroy failed", getattr(actor, "id", "?"), exc, flush=True)


def capture_clip(client, world, *, clip_id, map_name, weather_name, frames, traffic_n, seed, out_root):
    out = Path(out_root) / "clips" / clip_id
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("rgb", "target_depth", "target_depth_raw", "target_semantic",
                "target_semantic_raw", "labels"):
        (out / sub).mkdir(exist_ok=True)
    tm = client.get_trafficmanager(8000)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    settings.no_rendering_mode = False
    world.apply_settings(settings)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(int(seed))

    library = world.get_blueprint_library()
    rng = random.Random(seed)
    spawn_points = list(world.get_map().get_spawn_points())
    rng.shuffle(spawn_points)
    hero_bp = library.filter("vehicle.lincoln.mkz*")[0]
    hero_bp.set_attribute("role_name", "hero")
    # Choose a black-ish sedan when the attribute exists.
    if hero_bp.has_attribute("color"):
        try:
            hero_bp.set_attribute("color", "20,20,20")
        except Exception:
            pass
    hero = None
    for sp in spawn_points:
        hero = world.try_spawn_actor(hero_bp, sp)
        if hero is not None:
            break
    if hero is None:
        raise RuntimeError("no hero spawn")
    hero.set_autopilot(True, tm.get_port())
    spawned = [hero]
    print("clip", clip_id, "map", map_name, "hero", hero.id, "spawn", pose(hero.get_transform()), flush=True)

    # Nearby traffic; skip spawn points that are already occupied.
    car_bps = [bp for bp in library.filter("vehicle.*")
               if int(bp.get_attribute("number_of_wheels").as_int()) == 4]
    for sp in spawn_points:
        if len(spawned) >= traffic_n + 1:
            break
        if hero.get_location().distance(sp.location) < 8.0:
            continue
        bp = car_bps[rng.randrange(len(car_bps))]
        bp.set_attribute("role_name", "autopilot")
        other = world.try_spawn_actor(bp, sp)
        if other is not None:
            other.set_autopilot(True, tm.get_port())
            spawned.append(other)
    print("clip", clip_id, "traffic", len(spawned) - 1, flush=True)

    sensors = []
    sinks = {}
    for name, (x, y, z, yaw, pitch, fov) in CAMERAS_SPEC.items():
        bp = camera_bp(library, "sensor.camera.rgb", fov)
        sensor = world.spawn_actor(bp, carla.Transform(
            carla.Location(x, y, z), carla.Rotation(pitch=pitch, yaw=yaw)), attach_to=hero)
        sink = Sink(name)
        sensor.listen(sink)
        sensors.append(sensor); sinks[name] = sink
        (out / "rgb" / name).mkdir(exist_ok=True)
    # Targeted depth/semantic are aligned with TARGET_FOLLOW.
    tf = CAMERAS_SPEC["TARGET_FOLLOW"]
    target_transform = carla.Transform(carla.Location(tf[0], tf[1], tf[2]),
                                       carla.Rotation(pitch=tf[4], yaw=tf[3]))
    for kind, name in (("sensor.camera.depth", "TARGET_DEPTH"),
                       ("sensor.camera.semantic_segmentation", "TARGET_SEMANTIC")):
        bp = camera_bp(library, kind, tf[5])
        sensor = world.spawn_actor(bp, target_transform, attach_to=hero)
        sink = Sink(name); sensor.listen(sink)
        sensors.append(sensor); sinks[name] = sink
    all_sinks = list(sinks.values())

    # Weather and warmup.
    world.set_weather(getattr(carla.WeatherParameters, weather_name))
    warmup = 18
    for _ in range(warmup):
        world.tick()
        wait_for(all_sinks, world.get_snapshot().frame)
    for sink in all_sinks:
        sink.frames.clear()
    print("clip", clip_id, "warmup done; capturing", frames, "frames", flush=True)

    camera_info = {}
    # Keep a stable mapping from sensor actor to camera name.
    name_to_sensor = {}
    rgb_sensors = [s for s in sensors if s.type_id == "sensor.camera.rgb"]
    for name, sensor in zip(CAMERAS_SPEC, rgb_sensors):
        name_to_sensor[name] = sensor
        t = sensor.get_transform()
        fov = CAMERAS_SPEC[name][5]
        focal = 0.5 * WIDTH / math.tan(math.radians(fov) / 2.0)
        ego_matrix = np.asarray(hero.get_transform().get_matrix(), dtype=np.float64)
        camera_matrix = np.asarray(t.get_matrix(), dtype=np.float64)
        rel = np.linalg.inv(ego_matrix) @ camera_matrix
        camera_info[name] = dict(spec=dict(x=CAMERAS_SPEC[name][0], y=CAMERAS_SPEC[name][1],
                                            z=CAMERAS_SPEC[name][2], yaw=CAMERAS_SPEC[name][3],
                                            pitch=CAMERAS_SPEC[name][4], fov=fov),
                                 intrinsic=[[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]],
                                 local_transform=[[round(float(x), 6) for x in row] for row in rel],
                                 launch_world_pose=pose(t))

    clip_meta = dict(clip_id=clip_id, map=map_name, weather=weather_name, seed=seed,
                     fps=10, fixed_delta_seconds=0.1, width=WIDTH, height=HEIGHT, frames=frames,
                     camera_order=list(CAMERAS_SPEC), cameras=camera_info)
    clip_meta["ego_id"] = hero.id
    (out / "meta.json").write_text(json.dumps(clip_meta, indent=2), encoding="utf-8")

    object_rows = []
    trajectory = []
    times = []
    start = time.perf_counter()
    for i in range(frames):
        world.tick()
        frame = world.get_snapshot().frame
        wait_for(all_sinks, frame)
        for name, sensor in name_to_sensor.items():
            image = sinks[name].frames.pop(frame)
            image.save_to_disk(str(out / "rgb" / name / f"{i:04d}.png"))
        depth_img = sinks["TARGET_DEPTH"].frames.pop(frame)
        depth_img.save_to_disk(
            str(out / "target_depth" / f"{i:04d}.png"), carla.ColorConverter.Depth)
        depth_bytes = np.frombuffer(depth_img.raw_data, dtype=np.uint8).copy()
        if depth_bytes.size == HEIGHT * WIDTH * 4:
            depth_bytes = depth_bytes.reshape(HEIGHT, WIDTH, 4)
        np.save(out / "target_depth_raw" / f"{i:04d}.npy", depth_bytes)
        semantic_img = sinks["TARGET_SEMANTIC"].frames.pop(frame)
        semantic_img.save_to_disk(
            str(out / "target_semantic" / f"{i:04d}.png"), carla.ColorConverter.CityScapesPalette)
        semantic_bytes = np.frombuffer(semantic_img.raw_data, dtype=np.uint8).copy()
        if semantic_bytes.size == HEIGHT * WIDTH * 4:
            semantic_bytes = semantic_bytes.reshape(HEIGHT, WIDTH, 4)
        np.save(out / "target_semantic_raw" / f"{i:04d}.npy", semantic_bytes)
        snap = world.get_snapshot()
        times.append(round(snap.timestamp.elapsed_seconds, 4))
        # The ego transform is local reference for cameras; explicit world pose is included below.
        objs = []
        for actor in world.get_actors():
            if actor.type_id.startswith(("vehicle.", "walker.")):
                objs.append(actor_record(actor, ego=actor.id == hero.id))
        object_rows.append(dict(index=i, frame=frame, sim_time=float(snap.timestamp.elapsed_seconds),
                                ego=actor_record(hero, ego=True),
                                cameras={name: pose(name_to_sensor[name].get_transform()) for name in name_to_sensor},
                                objects=objs))
        traj = actor_record(hero, ego=True)
        traj.update(index=i, frame=frame, sim_time=float(snap.timestamp.elapsed_seconds))
        trajectory.append(traj)
        if i % 5 == 0 or i == frames - 1:
            print("clip", clip_id, "frame", i + 1, "/", frames, "wall", round(time.perf_counter() - start, 1), flush=True)
    wall = time.perf_counter() - start
    (out / "objects.json").write_text(json.dumps(object_rows), encoding="utf-8")
    (out / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    clip_meta.update(sim_start=times[0] if times else None, sim_end=times[-1] if times else None,
                     wall_seconds=wall, observed_fps=frames / wall if wall > 0 else None)
    (out / "meta.json").write_text(json.dumps(clip_meta, indent=2), encoding="utf-8")
    cleanup(sensors + spawned)
    tm.set_synchronous_mode(False)
    world.apply_settings(original)
    print("clip", clip_id, "done", frames, "frames in", round(wall, 1), "s", flush=True)
    return clip_meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="clip000_town10_clear_noon")
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--traffic", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map", default="Town10HD_Opt")
    ap.add_argument("--load-map", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="output root (default: <repo>/output/carla_pilot)")
    args = ap.parse_args()
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(180.0)
    if args.load_map:
        print("loading map", args.map, flush=True)
        client.load_world(args.map)
    world = client.get_world()
    map_name = world.get_map().name.split("/")[-1]
    meta = capture_clip(client, world, clip_id=args.clip, map_name=map_name,
                        weather_name=args.weather, frames=args.frames,
                        traffic_n=args.traffic, seed=args.seed, out_root=args.out)
    print(json.dumps(meta, indent=2), flush=True)

if __name__ == "__main__":
    main()
