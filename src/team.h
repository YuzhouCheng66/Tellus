// Tellus: distributed localisation and mapping for a team of robots.
//
// Every robot keeps its own poses and its own copy of every landmark. Two kinds of factors connect robots: mutual
// observations, and Same-Landmark factors between two copies of one landmark. A robot solves its own system exactly and
// exchanges Gaussian beliefs with the others at the shared factors, and a small system of rigid motions corrects the team
// as a whole. This class runs all robots in one process.
#pragma once
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "config.h"
#include "world.h"

namespace tellus {

// A Gaussian over an increment, with precision L and information vector e.
struct Gaussian {
    Mat3 L = Mat3::Zero();
    Vec3 e = Vec3::Zero();
    Gaussian operator+(const Gaussian& g) const { return {L + g.L, e + g.e}; }
    Gaussian operator-(const Gaussian& g) const { return {L - g.L, e - g.e}; }
    Gaussian operator*(double s) const { return {L * s, e * s}; }
};

// A pose or a landmark copy of one robot.
struct Variable {
    int robot;
    int landmark;                     // number of the landmark, -1 for a pose
    Pose x;                           // estimate, about which all Gaussians below are expressed
    Pose anchor;                      // prior: mean
    Vec3 precision;                   // prior: precision
    Gaussian prior, belief;
    Vec3 mu = Vec3::Zero();           // mean of the belief
    Vec3 shift = Vec3::Zero();        // correction by the coarse level
    Vec3 moved = Vec3::Zero();        // sum of all increments so far
    std::vector<int> factors;
    bool held = false;                // part of the prior that eliminated poses left behind
    int row = -1;                     // first row in the robot's system, -1 if no factor of the robot constrains it
    int block = -1;                   // coarse level: its block
    Mat3 Ad;                          //   and the map from a motion of the block to its increment
    int dim() const { return landmark < 0 ? 3 : 2; }
};

struct Factor {
    enum Kind { Odometry, Observation, SameLandmark } kind;
    int var[2];
    bool shared = false;              // between two robots
    Pose motion;                      // odometry
    int sights = 0;                   // observations: of var[1] from var[0] and, if there are two, the other way round
    Vec2 z[2];
    double weight[2] = {1, 1};        // of the robust kernel
    Gaussian end[2];                  // potential: the diagonal blocks and
    Mat3 link;                        //   the block between var[0] and var[1]
    Gaussian message[2];              // to var[0] and var[1]
    bool active = true;
    bool fixed = false;               // one end has been eliminated, the message to the other stays
    bool heard = false;               // took part in the last exchange between robots
    Vec3 moved[2];                    // increments of the ends since the linearisation
    Gaussian to(int k, const Gaussian& cavity) const;
};

// Information matrix and vector over some variables of one robot.
struct System {
    std::vector<int> vars;
    MatX L;
    VecX e;
};

// Disjoint sets with union and find.
struct Sets {
    std::vector<int> parent;
    explicit Sets(int n) { while (n-- > 0) add(); }
    void add() { parent.push_back(static_cast<int>(parent.size())); }
    int find(int i) { while (parent[i] != i) i = parent[i] = parent[parent[i]]; return i; }
    void unite(int i, int j) { parent[find(j)] = find(i); }
};

class Team {
public:
    Team(const Config& config, const std::vector<Pose>& priors, const std::vector<Vec2>& beacons);
    void step(const Measurements& z);

    Pose pose(int robot) const { return vars[robots[robot].poses.back()].x; }   // current estimate
    std::vector<Pose> trajectory(int robot) const;                              // of all poses so far
    std::optional<Vec2> landmark(int robot, int k) const;                       // in the map of this robot

private:
    // An observation compared with its prediction from the current beliefs.
    struct Test {
        Vec2 r;
        Mat2 S;
        bool fails(double gate) const { return gate > 0 && r.dot(S.inverse() * r) > gate * gate; }
    };
    struct Copy {
        int var = -1;
        int seen = 0;                 // own observations
        int from = -1;                // the pose of the first one, and
        Vec2 z;                       //   its range and bearing
        bool received = false;        // started from another robot's copy
        bool insisted = false;        // started again because two own observations in a row contradicted it
        std::optional<Test> doubt;    // the last observation, if it contradicted the copy
        std::optional<Vec2> archived; // last estimate, if the copy is not active
    };
    struct Conditional {              // of an eliminated pose: mean - K (increments of vars since then)
        std::vector<int> vars;
        MatX K;
        Vec3 mean;
        VecX moved;
    };
    struct Robot {
        std::vector<int> poses;       // oldest first
        int first = 0;                // index of the oldest pose that is not eliminated
        std::vector<Copy> map;        // by landmark
        System prior;                 // left behind by eliminated poses
        std::vector<Conditional> eliminated;
        std::vector<int> active;      // all variables, copies first
        System own;                   // own factors and prior
        MatX X;                       // inverse Cholesky factor of the last solve
    };

    // the graph: team.cpp
    int add(int robot, int landmark, const Pose& x, const Vec3& sigma);
    int add(const Factor& f);
    void remove(int f);
    void advance(int robot, const Pose& motion);
    Test test(int observer, int target, const Vec2& z) const;
    void observe(int robot, int landmark, const Vec2& z);
    void meet(int a, int b, const Vec2& ab, const Vec2& ba);
    void restart(Copy& c, const Pose& mean);
    void shareMaps();
    bool full(const Robot& r) const;
    void eliminate(Robot& r);

    // the fine level: solver.cpp
    void optimise();
    void linearise(Factor& f) const;
    Gaussian prior(const Variable& v) const;
    System assemble(const std::vector<int>& ids, std::span<const int> poses, const System& prior);
    VecX stack(const std::vector<int>& ids, Vec3 Variable::*field) const;
    void solve(Robot& r);
    Mat3 covariance(const Variable& a, const Variable& b) const;
    void exchange(double damping);
    void reweight(Factor& f) const;
    void move();
    bool lost() { return cfg.lost > 0 && std::uniform_real_distribution<>()(radio) < cfg.lost; }

    // the coarse level: coarse.cpp
    struct Blocks;
    Blocks divide();
    void assemble(Blocks& s) const;
    void coarse();

    Config cfg;
    std::vector<Vec2> beacons;
    std::vector<Variable> vars;
    std::vector<Factor> factors;
    std::vector<int> unused;          // places of removed factors
    std::vector<Robot> robots;
    Sets teams;                       // robots that have shared a factor
    std::mt19937 radio;
};

// Run f on every element, in parallel. The result does not depend on the number of threads.
template <class T, class F>
void forEach(T& items, F f) {
    const int n = static_cast<int>(items.size());
#pragma omp parallel for schedule(dynamic, 1 + n / 256)
    for (int i = 0; i < n; ++i) f(items[i]);
}

}  // namespace tellus
