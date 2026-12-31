// The parameters. Most of them can be set by an option, see main.cpp.
#pragma once
#include "geometry.h"

namespace tellus {

struct Config {
    // the simulated team
    int robots = 16;
    int landmarks = 20;
    int beacons = 0;                         // so many of the landmarks have known positions
    int steps = 200;
    unsigned seed = 0;
    double range = 20;                       // of the sensor, in metres
    double corrupted = 0;                    // share of the observations replaced by random ones
    double lost = 0;                         // probability that an exchange of two robots, or the coarse level, is lost

    // standard deviations of the measurements
    Vec3 sigmaPrior{0.1, 0.1, 0.01};         // first pose: x, y, heading
    Vec3 sigmaOdometry{0.1, 0.01, 0.01};     // along the direction of travel, across it, heading
    Vec2 sigmaObservation{0.01, 0.05};       // range, bearing

    // the solver
    double sigmaSame = 0.005;                // of the Same-Landmark factors, in metres
    int cycles = 3;                          // Gauss-Newton cycles per step
    double damping = 0.2;                    // share of the last message in the new one
    bool coarse = true;                      // run the coarse level
    int window = 10;                         // age in steps at which a pose is eliminated, 0 keeps all poses
    double settled = 3;                      // but a pose stays, for up to 5 windows, while its variances sum to more than
                                             //   this, in units of those of an odometry step
    double kernel = 9;                       // threshold of the robust kernel, as a squared distance, 0 turns it off
    double gate = 5;                         // observation gate in standard deviations, 0 turns it off
    double radius = 0;                       // of the active map around a robot, 0 keeps the whole map active
};

}  // namespace tellus
