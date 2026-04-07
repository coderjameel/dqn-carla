#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
master_collector.py — YOLOv8-compatible dataset collector for CARLA 0.9.15
GPU: CUDA_VISIBLE_DEVICES=7  |  Conda: carla_37  |  Python 3.7
"""

from __future__ import print_function

import glob
import math
import os
import queue
import random
import sys
import time
import numpy as np

# ── CARLA egg ──────────────────────────────────────────────────────────────────
CARLA_EGG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "PythonAPI", "carla", "dist",
    "carla-0.9.15-py3.7-linux-x86_64.egg",
)
if CARLA_EGG not in sys.path:
    sys.path.insert(0, CARLA_EGG)

import carla  # noqa: E402

# ── Config ─────────────────────────────────────────────────────────────────────
HOST            = "localhost"
PORT            = 2000
TM_PORT         = 9123          # custom TM port — avoids 8000 bind errors
TIMEOUT         = 60.0

IMG_W, IMG_H    = 640, 480
SENSOR_TICK     = 0.05          # seconds between captures (must be <= max_substep_delta_time * max_substeps = 0.1)
NUM_VEHICLES    = 20
TOTAL_FRAMES    = 500

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
IMG_DIR         = os.path.join(BASE_DIR, "images")
LBL_DIR         = os.path.join(BASE_DIR, "labels")

YOLO_CLASS_ID   = 0             # "vehicle"

# ── Helpers ────────────────────────────────────────────────────────────────────

def mkdir(p):
    if not os.path.exists(p):
        os.makedirs(p)


def build_projection_matrix(w, h, fov):
    """Returns the camera intrinsic matrix K."""
    focal = w / (2.0 * math.tan(math.radians(fov / 2.0)))
    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    return K


def get_image_point(loc, K, w2c):
    """Project a 3-D world point to 2-D pixel coordinates."""
    point = np.array([loc.x, loc.y, loc.z, 1.0])
    point_cam = np.dot(w2c, point)
    # CARLA uses a left-handed system; swap y/z for standard camera coords
    point_cam = np.array([point_cam[1], -point_cam[2], point_cam[0]])
    if point_cam[2] < 0.01:          # behind camera
        return None
    point_img = np.dot(K, point_cam)
    x = point_img[0] / point_img[2]
    y = point_img[1] / point_img[2]
    return x, y


def bbox_vertices(actor):
    """Return the 8 world-space corners of an actor's bounding box."""
    bb   = actor.bounding_box
    ext  = bb.extent
    loc  = actor.get_location()
    rot  = actor.get_transform().rotation

    # 8 corners in local space
    corners_local = [
        carla.Location(x= ext.x, y= ext.y, z= ext.z),
        carla.Location(x= ext.x, y=-ext.y, z= ext.z),
        carla.Location(x=-ext.x, y= ext.y, z= ext.z),
        carla.Location(x=-ext.x, y=-ext.y, z= ext.z),
        carla.Location(x= ext.x, y= ext.y, z=-ext.z),
        carla.Location(x= ext.x, y=-ext.y, z=-ext.z),
        carla.Location(x=-ext.x, y= ext.y, z=-ext.z),
        carla.Location(x=-ext.x, y=-ext.y, z=-ext.z),
    ]

    transform = actor.get_transform()
    world_corners = []
    for c in corners_local:
        wc = transform.transform(c)
        world_corners.append(wc)
    return world_corners


def project_bbox_to_yolo(actor, K, w2c, img_w, img_h):
    """
    Returns (cx, cy, w, h) normalised to [0,1] or None if not visible.
    """
    corners = bbox_vertices(actor)
    xs, ys  = [], []
    for wc in corners:
        pt = get_image_point(wc, K, w2c)
        if pt is None:
            continue
        xs.append(pt[0])
        ys.append(pt[1])

    if len(xs) < 2:
        return None

    x_min, x_max = max(0, min(xs)), min(img_w, max(xs))
    y_min, y_max = max(0, min(ys)), min(img_h, max(ys))

    if x_max <= x_min or y_max <= y_min:
        return None

    cx = ((x_min + x_max) / 2.0) / img_w
    cy = ((y_min + y_max) / 2.0) / img_h
    bw = (x_max - x_min) / img_w
    bh = (y_max - y_min) / img_h
    return cx, cy, bw, bh


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    mkdir(IMG_DIR)
    mkdir(LBL_DIR)

    client  = carla.Client(HOST, PORT)
    client.set_timeout(TIMEOUT)
    world   = client.get_world()
    print("[INFO] Connected to map: {}".format(world.get_map().name))

    # ── Synchronous mode ──────────────────────────────────────────────────────
    settings = world.get_settings()
    settings.synchronous_mode       = True
    settings.fixed_delta_seconds    = SENSOR_TICK
    world.apply_settings(settings)
    print("[INFO] Synchronous mode ON  (tick={:.1f}s)".format(SENSOR_TICK))

    # ── Traffic Manager ───────────────────────────────────────────────────────
    tm = client.get_trafficmanager(TM_PORT)
    tm.set_synchronous_mode(True)
    tm.set_global_distance_to_leading_vehicle(2.5)

    blueprint_lib = world.get_blueprint_library()
    spawn_points   = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)

    vehicle_bps = blueprint_lib.filter("vehicle.*")
    vehicle_list = []

    print("[INFO] Spawning {} vehicles ...".format(NUM_VEHICLES))
    for i in range(min(NUM_VEHICLES, len(spawn_points))):
        bp = random.choice(vehicle_bps)
        if bp.has_attribute("color"):
            bp.set_attribute("color", random.choice(
                bp.get_attribute("color").recommended_values))
        actor = world.try_spawn_actor(bp, spawn_points[i])
        if actor:
            actor.set_autopilot(True, TM_PORT)
            vehicle_list.append(actor)

    print("[INFO] Spawned {} vehicles.".format(len(vehicle_list)))

    # ── Ego vehicle + camera ──────────────────────────────────────────────────
    ego_bp = blueprint_lib.find("vehicle.lincoln.mkz_2020")
    if ego_bp is None:
        ego_bp = random.choice(vehicle_bps)
    ego_bp.set_attribute("role_name", "hero")

    ego = None
    for sp in spawn_points[NUM_VEHICLES:]:
        ego = world.try_spawn_actor(ego_bp, sp)
        if ego:
            break
    if ego is None:
        ego = world.try_spawn_actor(ego_bp, random.choice(spawn_points))
    assert ego is not None, "Could not spawn ego vehicle!"
    ego.set_autopilot(True, TM_PORT)
    vehicle_list.append(ego)
    print("[INFO] Ego vehicle spawned: {}".format(ego.id))

    # Camera attached to ego
    cam_bp = blueprint_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x",  str(IMG_W))
    cam_bp.set_attribute("image_size_y",  str(IMG_H))
    cam_bp.set_attribute("fov",           "90")
    cam_bp.set_attribute("sensor_tick",   str(SENSOR_TICK))

    cam_transform = carla.Transform(
        carla.Location(x=1.5, z=2.4),
        carla.Rotation(pitch=0.0)
    )
    camera = world.spawn_actor(cam_bp, cam_transform, attach_to=ego)
    print("[INFO] Camera attached ({}x{}, fov=90).".format(IMG_W, IMG_H))

    # Intrinsic matrix
    K = build_projection_matrix(IMG_W, IMG_H, 90.0)

    # ── Image queue ───────────────────────────────────────────────────────────
    img_queue = queue.Queue()
    camera.listen(img_queue.put)

    # ── Collection loop ───────────────────────────────────────────────────────
    frame_count  = 0
    saved_count  = 0

    print("[INFO] Starting collection — {} frames ...".format(TOTAL_FRAMES))
    # Warm-up ticks
    for _ in range(10):
        world.tick()
        try:
            img_queue.get(timeout=2.0)
        except queue.Empty:
            pass

    try:
        while frame_count < TOTAL_FRAMES:
            world.tick()

            try:
                image = img_queue.get(timeout=4.0)
            except queue.Empty:
                print("[WARN] Frame {} timed out, skipping.".format(frame_count))
                frame_count += 1
                continue

            # Camera world-to-camera matrix
            cam_transform_world = camera.get_transform()
            w2c = np.array(
                cam_transform_world.get_inverse_matrix()
            )

            # Collect YOLO labels
            lines = []
            for v in world.get_actors().filter("vehicle.*"):
                if v.id == ego.id:
                    continue
                # Rough distance cull — only label vehicles < 60 m away
                dist = ego.get_location().distance(v.get_location())
                if dist > 60.0:
                    continue
                result = project_bbox_to_yolo(v, K, w2c, IMG_W, IMG_H)
                if result is None:
                    continue
                cx, cy, bw, bh = result
                # Sanity-check values are in (0,1)
                if not (0 < cx < 1 and 0 < cy < 1 and 0 < bw < 1 and 0 < bh < 1):
                    continue
                lines.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(
                    YOLO_CLASS_ID, cx, cy, bw, bh))

            stem = "frame_{:05d}".format(saved_count)

            # Save image
            img_path = os.path.join(IMG_DIR, stem + ".png")
            image.save_to_disk(img_path)

            # Save label (empty file is valid YOLO — means background)
            lbl_path = os.path.join(LBL_DIR, stem + ".txt")
            with open(lbl_path, "w") as f:
                f.write("\n".join(lines))

            saved_count += 1
            frame_count += 1

            if saved_count % 50 == 0:
                print("[INFO] Saved {}/{} frames ...".format(saved_count, TOTAL_FRAMES))

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")

    finally:
        print("[INFO] Cleaning up ...")
        camera.stop()
        camera.destroy()
        client.apply_batch([carla.command.DestroyActor(v) for v in vehicle_list])

        # Restore async mode
        settings = world.get_settings()
        settings.synchronous_mode    = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        print("[INFO] World restored to async mode.")

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  COLLECTION COMPLETE")
    print("="*60)
    print("  Total images saved : {}".format(saved_count))
    print("  Image directory    : {}".format(IMG_DIR))
    print("  Label directory    : {}".format(LBL_DIR))
    print("  To inspect first 5 labels run:")
    print("    head -n 5 {}/frame_0000*.txt".format(LBL_DIR))
    print("="*60)


if __name__ == "__main__":
    main()
