// The simulated world: point landmarks in a square arena and robots that walk at random.
#pragma once
#include <map>
#include <random>
#include <utility>
#include <vector>

#include "config.h"

namespace tellus {

using Observations = std::map<std::pair<int, int>, Vec2>;   // (observer, target) -> range, bearing

struct Measurements {
    std::vector<Pose> odometry;   // per robot, its motion since the last step
    Observations landmarks;       // the target is a landmark
    Observations robots;          // the target is another robot
};

class World {
public:
    explicit World(const Config& config);
    Measurements step();

    std::vector<Pose> robots;       // true poses
    std::vector<Vec2> landmarks;    // true positions
    std::vector<Pose> priors;       // what the robots are told about their first poses

private:
    void observe(const Pose& from, const Vec2& target, std::pair<int, int> key, Observations& out);

    Config cfg;
    std::mt19937 motion, sensor, outliers;   // one stream per purpose, so that settings of one seed stay comparable
};

}  // namespace tellus
