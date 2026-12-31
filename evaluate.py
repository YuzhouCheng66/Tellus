"""Compares a run with the truth and with the centralised MAP estimate, computed by GTSAM.

    build/tellus --robots 16 --out run
    python evaluate.py run [other]

The MAP estimate uses all measurements of the team and one variable per landmark. If a second run is named, the
measurements are taken from there, for example those of the same seed without corrupted observations.
"""
import csv
import sys

import gtsam
import numpy as np
from gtsam import Pose2, Rot2, symbol


def read(run, name):
    with open(f"{run}/{name}.csv") as file:
        return [{k: v if k == "kind" else float(v or 0) for k, v in row.items()} for row in csv.DictReader(file)]


def pose(robot, step):
    return symbol("x", int(robot) * 100000 + int(step))


def landmark(k):
    return symbol("l", int(k))


def centralised(measurements, poses, copies):
    """The MAP estimate of all poses and landmarks, starting from the estimates of a run."""
    graph, start = gtsam.NonlinearFactorGraph(), gtsam.Values()
    noise, known = {}, gtsam.noiseModel.Isotropic.Sigma(2, 1e-4)
    for p in poses:
        start.insert(pose(p["robot"], p["step"]), Pose2(p["online_x"], p["online_y"], p["online_heading"]))
    for k, c in {c["landmark"]: c for c in copies}.items():
        start.insert(landmark(k), np.array([c["x"], c["y"]]))
    for m in measurements:
        kind, key, x, y = m["kind"], pose(m["robot"], m["step"]), m["x"], m["y"]
        if kind.startswith("sigma"):   # GTSAM puts the bearing before the range
            sigmas = [y, x] if kind == "sigma_observation" else [x, y, m["heading"]]
            noise[kind] = gtsam.noiseModel.Diagonal.Sigmas(np.array(sigmas))
        elif kind == "beacon" and start.exists(landmark(m["target"])):   # some robot saw it
            graph.add(gtsam.PriorFactorPoint2(landmark(m["target"]), np.array([x, y]), known))
        elif kind == "prior":
            graph.add(gtsam.PriorFactorPose2(key, Pose2(x, y, m["heading"]), noise["sigma_prior"]))
        elif kind == "odometry":
            last = pose(m["robot"], m["step"] - 1)
            graph.add(gtsam.BetweenFactorPose2(last, key, Pose2(x, y, m["heading"]), noise["sigma_odometry"]))
        elif kind == "landmark":
            graph.add(gtsam.BearingRangeFactor2D(key, landmark(m["target"]), Rot2(y), x, noise["sigma_observation"]))
        elif kind == "robot":
            other = pose(m["target"], m["step"])
            graph.add(gtsam.BearingRangeFactorPose2(key, other, Rot2(y), x, noise["sigma_observation"]))
    settings = gtsam.LevenbergMarquardtParams()
    settings.setRelativeErrorTol(1e-8)
    return gtsam.LevenbergMarquardtOptimizer(graph, start, settings).optimize()


def positions(rows, name=""):
    return np.array([(r[name + "x"], r[name + "y"]) for r in rows]).reshape(-1, 2)


def rms(a, b):
    return 1000 * np.sqrt(((a - b) ** 2).sum(axis=1).mean())


def main(run, other=None):
    poses, copies = read(run, "poses"), read(run, "landmarks")
    best = centralised(read(other or run, "measurements"), poses, copies)
    best_poses = np.array([best.atPose2(pose(p["robot"], p["step"])).translation() for p in poses])
    best_map = np.array([best.atPoint2(landmark(c["landmark"])) for c in copies]).reshape(-1, 2)
    truth, online, final = (positions(poses, name) for name in ("true_", "online_", "final_"))
    true_map, own_map = positions(copies, "true_"), positions(copies)
    print("rms distance in mm   online poses   final poses   landmark copies")
    print(f"Tellus to the truth {rms(online, truth):13.2f} {rms(final, truth):13.2f} {rms(own_map, true_map):17.2f}")
    print(f"MAP to the truth    {'':13} {rms(best_poses, truth):13.2f} {rms(best_map, true_map):17.2f}")
    print(f"Tellus to the MAP   {'':13} {rms(final, best_poses):13.2f} {rms(own_map, best_map):17.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
