// The factor graph: new measurements, the map each robot shares with the others, and the elimination of old poses.
#include "team.h"

namespace tellus {
namespace {

// sigmas of the priors
const Vec3 kNewPose(5, 5, 5);         // weak ones, which keep new variables regular
const Vec3 kNewCopy(100, 100, 1);
const Vec3 kBeacon(1e-4, 1e-4, 1);    // of a known position
constexpr double kShared = 2;         // a copy with a larger sigma, in metres, is not offered to others

}  // namespace

Team::Team(const Config& config, const std::vector<Pose>& priors, const std::vector<Vec2>& beacons)
    : cfg(config), beacons(beacons), robots(priors.size()), teams(static_cast<int>(priors.size())), radio(cfg.seed + 7) {
    for (size_t i = 0; i < priors.size(); ++i) {
        robots[i].map.resize(cfg.landmarks);
        robots[i].poses.push_back(add(static_cast<int>(i), -1, priors[i], cfg.sigmaPrior));
    }
}

void Team::step(const Measurements& z) {
    for (size_t i = 0; i < robots.size(); ++i) advance(static_cast<int>(i), z.odometry[i]);
    for (const auto& [key, rb] : z.landmarks) observe(key.first, key.second, rb);
    for (const auto& [key, rb] : z.robots) {   // a one-sided observation is not used
        const auto back = z.robots.find({key.second, key.first});
        if (key.first < key.second && back != z.robots.end()) meet(key.first, key.second, rb, back->second);
    }
    shareMaps();
    for (Robot& r : robots)
        while (cfg.window > 0 && full(r)) eliminate(r);
    optimise();
}

// The oldest pose leaves the window once it is well known, and in any case after five times the length of the window.
bool Team::full(const Robot& r) const {
    const int n = static_cast<int>(r.poses.size()) - r.first;
    const Mat3 S = vars[r.poses[r.first]].belief.L.inverse();
    const bool settled = S.diagonal().cwiseQuotient(cfg.sigmaOdometry.cwiseAbs2()).sum() <= cfg.settled;
    return n > 5 * cfg.window || (n > cfg.window && settled);
}

int Team::add(int robot, int landmark, const Pose& x, const Vec3& sigma) {
    Variable v{.robot = robot, .landmark = landmark, .x = x, .anchor = x, .precision = sigma.cwiseAbs2().cwiseInverse()};
    v.belief.L = v.precision.asDiagonal();
    vars.push_back(v);
    return static_cast<int>(vars.size()) - 1;
}

int Team::add(const Factor& f) {
    if (unused.empty()) {
        unused.push_back(static_cast<int>(factors.size()));
        factors.emplace_back();
    }
    const int id = unused.back();
    unused.pop_back();
    factors[id] = f;
    for (int v : f.var) vars[v].factors.push_back(id);
    return id;
}

void Team::remove(int f) {
    for (int v : factors[f].var) std::erase(vars[v].factors, f);
    factors[f].active = false;
    unused.push_back(f);
}

// A new pose, predicted by odometry.
void Team::advance(int robot, const Pose& motion) {
    Robot& r = robots[robot];
    const int last = r.poses.back(), next = add(robot, -1, vars[last].x * motion, kNewPose);
    const Mat3 A = adjoint(motion.inverse());
    const Mat3 noise = cfg.sigmaOdometry.cwiseAbs2().asDiagonal();
    vars[next].belief.L = (noise + A * vars[last].belief.L.inverse() * A.transpose()).inverse();
    r.poses.push_back(next);
    linearise(factors[add({.kind = Factor::Odometry, .var = {last, next}, .motion = motion})]);
}

Team::Test Team::test(int observer, int target, const Vec2& z) const {
    const Variable &o = vars[observer], &t = vars[target];
    const Sight s = sight(o.x, t.x, z);
    const Mat2 noise = cfg.sigmaObservation.cwiseAbs2().asDiagonal();
    return {s.r, noise + s.Jo * o.belief.L.inverse() * s.Jo.transpose() + s.Jt * t.belief.L.inverse() * s.Jt.transpose()};
}

// A landmark observation. If it contradicts the map it is dropped, unless it is the second in a row that says the same.
// Then the copy itself is wrong and starts again. So does, at once, a copy with a single observation behind it.
void Team::observe(int robot, int landmark, const Vec2& z) {
    Copy& c = robots[robot].map[landmark];
    const int pose = robots[robot].poses.back();
    const bool beacon = landmark < static_cast<int>(beacons.size());
    const Pose seen(vars[pose].x * toPoint(z));
    if (c.var < 0) c.var = add(robot, landmark, beacon ? Pose(beacons[landmark]) : seen, beacon ? kBeacon : kNewCopy);
    if (const Test t = test(pose, c.var, z); t.fails(cfg.gate)) {
        if (beacon) return;
        const bool sure = c.seen > 1 || c.received;
        const auto agrees = [&t, this](const Test& last) {
            return !Test{{t.r(0) - last.r(0), wrap(t.r(1) - last.r(1))}, t.S + last.S}.fails(cfg.gate);
        };
        if (sure && !(c.doubt && agrees(*c.doubt))) {
            c.doubt = t;
            return;
        }
        restart(c, seen);
        c.insisted = sure;
    }
    c.doubt.reset();
    if (c.seen++ == 0) c.from = pose, c.z = z;
    add({.kind = Factor::Observation, .var = {pose, c.var}, .sights = 1, .z = {z}});
}

// Two robots that see each other: one factor with both observations.
void Team::meet(int a, int b, const Vec2& ab, const Vec2& ba) {
    const int p = robots[a].poses.back(), q = robots[b].poses.back();
    if (test(p, q, ab).fails(cfg.gate) || test(q, p, ba).fails(cfg.gate)) return;
    add({.kind = Factor::Observation, .var = {p, q}, .shared = true, .sights = 2, .z = {ab, ba}});
    teams.unite(a, b);
}

// A copy loses its observations and links and starts again at a new position. The prior of eliminated poses cannot be
// taken back, so a copy that is part of it keeps its estimate.
void Team::restart(Copy& c, const Pose& mean) {
    Variable& v = vars[c.var];
    while (!v.factors.empty()) remove(v.factors.back());
    v.anchor = mean;
    if (!v.held) v.x = mean;
    v.belief.L = v.precision.asDiagonal();
    c = Copy{.var = c.var};
}

// Every robot links its copies to those that others have confirmed, unless the two are already connected. The links of a
// landmark therefore form a tree. A robot without a copy starts one from the other's estimate.
void Team::shareMaps() {
    const int n = static_cast<int>(robots.size());
    const auto distance = [&](int robot, const Vec2& p) { return (p - pose(robot).t).norm(); };
    if (cfg.radius > 0)   // copies known only from others rest while their landmark is far away
        for (int a = 0; a < n; ++a)
            for (Copy& c : robots[a].map) {
                if (c.var < 0 || c.seen > 0 || distance(a, vars[c.var].x.t) < 1.25 * cfg.radius) continue;
                while (!vars[c.var].factors.empty()) remove(vars[c.var].factors.back());
                c = Copy{.archived = vars[c.var].x.t};
            }

    Sets trees(static_cast<int>(vars.size()));
    for (const Factor& f : factors)
        if (f.active && f.kind == Factor::SameLandmark) trees.unite(f.var[0], f.var[1]);
    for (int k = static_cast<int>(beacons.size()); k < cfg.landmarks; ++k)
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
                Copy &c = robots[a].map[k], &other = robots[b].map[k];
                if (a == b || other.seen < 2) continue;
                if (c.var >= 0 && trees.find(c.var) == trees.find(other.var)) continue;
                if (vars[other.var].belief.L.inverse().topLeftCorner<2, 2>().trace() > 2 * kShared * kShared) continue;
                const Pose mean = vars[other.var].x;
                if (c.var < 0) {
                    if (cfg.radius > 0 && distance(a, mean.t) > cfg.radius) continue;
                    c.var = add(a, k, mean, kNewCopy);
                    c.received = true;
                    trees.add();
                } else if (c.seen == 1 && !c.received && !c.insisted && test(c.from, other.var, c.z).fails(cfg.gate)) {
                    // the only observation behind this copy contradicts the other one: drop it if that is still possible
                    if (vars[c.var].held || vars[c.var].factors.size() > 1) continue;
                    restart(c, mean);
                    c.received = true;
                }
                add({.kind = Factor::SameLandmark, .var = {c.var, other.var}, .shared = true});
                trees.unite(c.var, other.var);
                teams.unite(a, b);
            }
}

// Eliminate the oldest pose of a robot. All terms on it, including the prior left by earlier poses, become a prior on the
// next pose and on the landmarks seen so far. Its conditional is kept, so that the pose can still be recovered.
void Team::eliminate(Robot& r) {
    const int p = r.poses[r.first];
    std::vector<int> ids{p, r.poses[r.first + 1]};
    for (int v : r.prior.vars)
        if (v != p) ids.push_back(v);
    for (int f : vars[p].factors) {
        const int l = factors[f].var[1];
        if (factors[f].shared || factors[f].kind != Factor::Observation || vars[l].held) continue;
        vars[l].held = true;
        ids.push_back(l);
    }
    System s = assemble(ids, {&p, 1}, r.prior);
    Gaussian u = r.first == 0 ? prior(vars[p]) : Gaussian{};   // the weak priors of later poses are dropped
    for (int f : vars[p].factors)
        if (factors[f].shared) u = u + factors[f].message[factors[f].var[1] == p];
    s.L.topLeftCorner<3, 3>() += u.L;
    s.e.head<3>() += u.e;

    const int n = static_cast<int>(s.e.size()) - 3;
    const Mat3 S = s.L.topLeftCorner<3, 3>().inverse();
    const MatX B = s.L.topRightCorner(3, n);
    ids.erase(ids.begin());
    r.eliminated.push_back({ids, S * B, S * s.e.head<3>(), stack(ids, &Variable::moved)});
    const Conditional& c = r.eliminated.back();
    r.prior = {ids, s.L.bottomRightCorner(n, n) - B.transpose() * c.K, s.e.tail(n) - B.transpose() * c.mean};

    for (int f : std::vector<int>(vars[p].factors)) {
        if (factors[f].shared && !factors[f].fixed) factors[f].fixed = true;
        else remove(f);
    }
    vars[p].factors.clear();
    ++r.first;
}

std::vector<Pose> Team::trajectory(int robot) const {
    const Robot& r = robots[robot];
    std::vector<Pose> out(r.poses.size());
    Vec3 u = Vec3::Zero();
    for (int i = static_cast<int>(out.size()) - 1; i >= 0; --i) {
        if (i < r.first) {   // back-substitution, u is still that of the next pose
            const Conditional& c = r.eliminated[i];
            VecX d = stack(c.vars, &Variable::moved) - c.moved;
            d.head<3>() += u;
            u = c.mean - c.K * d;
        }
        out[i] = vars[r.poses[i]].x * Exp(u);
    }
    return out;
}

std::optional<Vec2> Team::landmark(int robot, int k) const {
    const Copy& c = robots[robot].map[k];
    return c.var < 0 ? c.archived : vars[c.var].x.t;
}

}  // namespace tellus
