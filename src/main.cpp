// Simulates a team of robots that runs Tellus.   tellus --robots 64 --range 30 --out run
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include "team.h"
#include "world.h"

using namespace tellus;

namespace {

struct Record {   // of one step
    Measurements z;
    std::vector<Pose> truth, online;
};

// Reads "--name value" pairs.
bool parse(int argc, char** argv, Config& c, std::string& out) {
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        std::istringstream value(i + 1 < argc ? argv[i + 1] : "");
        bool ok = false;
        const auto option = [&](const char* key, auto& field) { if (name == key) ok = value >> field && value.eof(); };
        option("--robots", c.robots);
        option("--landmarks", c.landmarks);
        option("--beacons", c.beacons);
        option("--steps", c.steps);
        option("--seed", c.seed);
        option("--range", c.range);
        option("--sigma-range", c.sigmaObservation(0));
        option("--sigma-bearing", c.sigmaObservation(1));
        option("--corrupted", c.corrupted);
        option("--lost", c.lost);
        option("--sigma-same", c.sigmaSame);
        option("--cycles", c.cycles);
        option("--damping", c.damping);
        option("--coarse", c.coarse);
        option("--window", c.window);
        option("--settled", c.settled);
        option("--kernel", c.kernel);
        option("--gate", c.gate);
        option("--radius", c.radius);
        option("--out", out);
        if (!ok) {
            std::cerr << "cannot read option " << name << ", see src/main.cpp and src/config.h\n";
            return false;
        }
    }
    c.beacons = std::min(c.beacons, c.landmarks);
    return true;
}

// A table in a file. Every call adds a row. Vectors and poses fill several cells.
struct Table {
    std::ofstream file;
    explicit Table(const std::string& path) : file(path) { file.precision(12); }

    template <class... T>
    void operator()(const T&... cells) {
        const char* comma = "";
        ((file << std::exchange(comma, ","), write(cells)), ...);
        file << '\n';
    }
    void write(const auto& cell) { file << cell; }
    void write(const Pose& x) { write(Vec3(x.t.x(), x.t.y(), x.angle())); }
    template <int N>
    void write(const Eigen::Matrix<double, N, 1>& v) {
        file << v.transpose().format({Eigen::StreamPrecision, Eigen::DontAlignCols, ","});
    }
};

void save(const std::string& dir, const Config& cfg, const World& world, const Team& team, const std::vector<Record>& log) {
    std::filesystem::create_directories(dir);
    Table m(dir + "/measurements.csv"), p(dir + "/poses.csv"), l(dir + "/landmarks.csv");
    m("kind,step,robot,target,x,y,heading");
    m("sigma_prior", 0, "", "", cfg.sigmaPrior);
    m("sigma_odometry", 0, "", "", cfg.sigmaOdometry);
    m("sigma_observation", 0, "", "", cfg.sigmaObservation, "");
    for (int k = 0; k < cfg.beacons; ++k) m("beacon", 0, "", k, world.landmarks[k], "");
    for (int i = 0; i < cfg.robots; ++i) m("prior", 0, i, "", world.priors[i]);
    for (size_t t = 1; t < log.size(); ++t) {
        const Measurements& z = log[t].z;
        for (int i = 0; i < cfg.robots; ++i) m("odometry", t, i, "", z.odometry[i]);
        for (const auto& [key, rb] : z.landmarks) m("landmark", t, key.first, key.second, rb, "");
        for (const auto& [key, rb] : z.robots) m("robot", t, key.first, key.second, rb, "");
    }
    p("robot,step,true_x,true_y,true_heading,online_x,online_y,online_heading,final_x,final_y,final_heading");
    l("robot,landmark,true_x,true_y,x,y");
    for (int i = 0; i < cfg.robots; ++i) {
        const std::vector<Pose> final = team.trajectory(i);
        for (size_t t = 0; t < log.size(); ++t) p(i, t, log[t].truth[i], log[t].online[i], final[t]);
        for (int k = 0; k < cfg.landmarks; ++k)
            if (const auto x = team.landmark(i, k)) l(i, k, world.landmarks[k], *x);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    std::string out;
    if (!parse(argc, argv, cfg, out)) return 1;

    World world(cfg);
    Team team(cfg, world.priors, {world.landmarks.begin(), world.landmarks.begin() + cfg.beacons});
    std::vector<Record> log{{{}, world.robots, world.priors}};
    std::chrono::duration<double, std::milli> time{0};
    for (int t = 0; t < cfg.steps; ++t) {
        Record r{world.step(), world.robots, {}};
        const auto start = std::chrono::steady_clock::now();
        team.step(r.z);
        time += std::chrono::steady_clock::now() - start;
        for (int i = 0; i < cfg.robots; ++i) r.online.push_back(team.pose(i));
        log.push_back(std::move(r));
    }

    double poses = 0, copies = 0, count = 0;
    for (const Record& r : log)
        for (int i = 0; i < cfg.robots; ++i) poses += (r.online[i].t - r.truth[i].t).squaredNorm();
    for (int i = 0; i < cfg.robots; ++i)
        for (int k = 0; k < cfg.landmarks; ++k)
            if (const auto x = team.landmark(i, k)) copies += (*x - world.landmarks[k]).squaredNorm(), ++count;
    std::printf("rms error: online poses %.1f mm, landmark copies %.1f mm; time per step of the team: %.1f ms\n",
                1000 * std::sqrt(poses / (cfg.robots * log.size())), 1000 * std::sqrt(copies / std::max(count, 1.0)),
                time.count() / std::max(cfg.steps, 1));
    if (!out.empty()) save(out, cfg, world, team, log);
}
