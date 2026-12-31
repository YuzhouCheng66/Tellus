#include "world.h"

namespace tellus {
namespace {

constexpr double kArena = 50;    // half the side of the arena
constexpr double kCentre = 40;   // robots start and landmarks lie within this distance of the axes

double uniform(std::mt19937& g, double limit) { return std::uniform_real_distribution<>(-limit, limit)(g); }
double normal(std::mt19937& g) { return std::normal_distribution<>()(g); }

}  // namespace

World::World(const Config& config) : cfg(config), motion(cfg.seed + 1), sensor(cfg.seed + 2), outliers(cfg.seed + 4) {
    std::mt19937 places(cfg.seed * 7919 + 11), start(cfg.seed + 5);
    for (int i = 0; i < cfg.landmarks; ++i) {
        const double y = uniform(places, kCentre), x = uniform(places, kCentre);
        landmarks.emplace_back(x, y);
    }
    for (int i = 0; i < cfg.robots; ++i) {
        const double a = uniform(motion, M_PI), y = uniform(motion, kCentre), x = uniform(motion, kCentre);
        robots.emplace_back(x, y, a);
        std::normal_distribution<> n;
        Vec3 u;
        for (int k = 0; k < 3; ++k) u(k) = cfg.sigmaPrior(k) * n(start);
        priors.push_back(robots.back() * Exp(u));
    }
}

Measurements World::step() {
    Measurements z;
    for (Pose& x : robots) {
        Vec3 u, noise;
        Pose next;
        for (double spread = 0.1;; spread += 0.1) {   // about a metre ahead, turning harder until it stays inside
            for (int k = 0; k < 3; ++k) u(k) = (k == 0) + spread * normal(motion);
            next = x * Exp(u);
            if (next.t.cwiseAbs().maxCoeff() <= kArena) break;
        }
        x = next;
        for (int k = 2; k >= 0; --k) noise(k) = cfg.sigmaOdometry(k) * normal(motion);
        z.odometry.push_back(Exp(u + noise));
    }
    for (int i = 0; i < cfg.robots; ++i) {
        for (int k = 0; k < cfg.landmarks; ++k) observe(robots[i], landmarks[k], {i, k}, z.landmarks);
        for (int k = 0; k < cfg.robots; ++k)
            if (k != i) observe(robots[i], robots[k].t, {i, k}, z.robots);
    }
    return z;
}

void World::observe(const Pose& from, const Vec2& target, std::pair<int, int> key, Observations& out) {
    Vec2 z = toPolar(from.inverse() * target);
    if (z(0) < 0.1 || z(0) > cfg.range) return;
    for (int k = 0; k < 2; ++k) z(k) += cfg.sigmaObservation(k) * normal(sensor);
    if (cfg.corrupted > 0 && std::uniform_real_distribution<>()(outliers) < cfg.corrupted) {
        z(1) = uniform(outliers, M_PI);
        z(0) = std::uniform_real_distribution<>(0, cfg.range)(outliers);
    }
    out[key] = {z(0), wrap(z(1))};
}

}  // namespace tellus
