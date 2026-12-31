// The coarse level: rigid motions of the robots and of the whole team.
//
// The variables of a robot form blocks that move as one piece: single recent poses, runs of older poses, and landmark
// copies. The unknown d of a block is its motion in the global frame. The team has far fewer unknowns c, which move the
// blocks by d = P c. A pose moves with its robot and with its group, the poses of the whole team of the same age. A landmark
// copy moves with its landmark.
#include <algorithm>
#include <map>

#include "team.h"

namespace tellus {
namespace {

constexpr int kRecent = 5;   // the newest poses of a robot are blocks and groups of their own, all older ones one group
constexpr int kRun = 20;     // steps in a run of older poses

struct Block {
    int robot, row, dim;                        // place in the system of all blocks
    int unknown[2];                             // first rows of its unknowns in c, -1 for none
    std::map<int, Mat3> links;                  // to blocks of other robots
    Mat3 inverse;                               // of its diagonal block
};

struct Part {                                   // of one robot in the system of all blocks
    int first, last, row, size;                 // its blocks and rows
    MatX H;
};

}  // namespace

// The system H d = g of all blocks.
struct Team::Blocks {
    std::vector<Block> blocks;
    std::vector<Part> parts;
    int rows = 0, unknowns = 0;
    VecX g;

    // The part of H between two blocks of one robot. The unused dimension of a landmark copy has a one on the diagonal.
    Mat3 inner(const Block& a, const Block& b) const {
        const Part& p = parts[a.robot];
        Mat3 M = (&a == &b) * Mat3::Identity();
        M.topLeftCorner(a.dim, b.dim) = p.H.block(a.row - p.row, b.row - p.row, a.dim, b.dim);
        return M;
    }

    // Calls f(b, M) for every block b in the row of H that belongs to a.
    template <class F>
    void row(const Block& a, F f) const {
        for (int j = parts[a.robot].first; j < parts[a.robot].last; ++j) f(blocks[j], inner(a, blocks[j]));
        for (const auto& [j, M] : a.links) f(blocks[j], M);
    }

    VecX spread(const VecX& c) const {   // P c
        VecX d = VecX::Zero(rows);
        for (const Block& b : blocks)
            for (int u : b.unknown) if (u >= 0) d.segment(b.row, b.dim) += c.segment(u, b.dim);
        return d;
    }

    VecX gather(const VecX& d) const {   // P^T d
        VecX c = VecX::Zero(unknowns);
        for (const Block& b : blocks)
            for (int u : b.unknown) if (u >= 0) c.segment(u, b.dim) += d.segment(b.row, b.dim);
        return c;
    }

    VecX apply(const VecX& d) const {    // H d
        VecX out(rows);
        forEach(blocks, [&](const Block& a) {
            Vec3 x = Vec3::Zero();
            row(a, [&](const Block& b, const Mat3& M) { x += M.leftCols(b.dim) * d.segment(b.row, b.dim); });
            out.segment(a.row, a.dim) = x.head(a.dim);
        });
        return out;
    }

    MatX reduced() const {               // P^T H P, a sum with one term per robot
        MatX C = 1e-9 * MatX::Identity(unknowns, unknowns);
        for (const Block& a : blocks)
            row(a, [&](const Block& b, const Mat3& M) {
                for (int u : a.unknown)
                    for (int v : b.unknown)
                        if (u >= v && v >= 0) C.block(u, v, a.dim, b.dim) += M.topLeftCorner(a.dim, b.dim);
            });
        return C;
    }

    VecX relax(const VecX& r) const {    // one round of messages between the blocks for H d = r
        VecX d(rows);
        forEach(blocks, [&](const Block& a) {
            Gaussian belief{inner(a, a)};
            belief.e.head(a.dim) = r.segment(a.row, a.dim);
            row(a, [&](const Block& b, const Mat3& M) {
                if (&a == &b) return;
                const Mat3 K = M * b.inverse;
                belief.L -= K * M.transpose();
                belief.e -= K.leftCols(b.dim) * r.segment(b.row, b.dim);
            });
            d.segment(a.row, a.dim) = (belief.L.inverse() * belief.e).head(a.dim);
        });
        return d;
    }
};

// Divide the variables into blocks and number the unknowns: first the robots', then those of the groups and landmarks. The
// newest poses have no unknown of their own, because a common motion of all groups equals one of all robots.
Team::Blocks Team::divide() {
    Blocks s;
    s.parts.resize(robots.size());
    s.unknowns = 3 * static_cast<int>(robots.size());
    std::map<int, int> groups;                      // team -> first unknown
    std::map<std::pair<int, int>, int> landmarks;   // team, landmark -> first unknown
    for (int i = 0; i < static_cast<int>(robots.size()); ++i) {
        const Robot& r = robots[i];
        Part& p = s.parts[i];
        p.first = static_cast<int>(s.blocks.size());
        p.row = s.rows;
        const auto add = [&](int dim, int a, int b) {
            s.blocks.push_back({i, s.rows, dim, {a, b}, {}, {}});
            s.rows += dim;
        };
        const int team = teams.find(i), steps = static_cast<int>(r.poses.size());
        const auto [group, newTeam] = groups.try_emplace(team, s.unknowns);
        if (newTeam) s.unknowns += 3 * kRecent;
        for (int k = r.first; k < steps; ++k) {
            const int age = std::min(steps - 1 - k, kRecent);
            if (age < kRecent || k == r.first || k % kRun == 0) add(3, 3 * i, age ? group->second + 3 * (age - 1) : -1);
            Variable& v = vars[r.poses[k]];
            v.block = static_cast<int>(s.blocks.size()) - 1;
            v.Ad = adjoint(v.x.inverse());
        }
        for (const Copy& c : r.map) {
            if (c.var < 0) continue;
            Variable& v = vars[c.var];
            const auto [shift, newLandmark] = landmarks.try_emplace({team, v.landmark}, s.unknowns);
            if (newLandmark) s.unknowns += 2;
            v.block = static_cast<int>(s.blocks.size());
            v.Ad = Mat3::Identity();
            add(2, shift->second, -1);
        }
        p.last = static_cast<int>(s.blocks.size());
        p.size = s.rows - p.row;
    }
    return s;
}

// The system of the blocks, from the potentials of all factors and the solution of the fine level. Within a robot that
// solution is exact. The right-hand side comes from the shared factors alone, for which the fine level used messages. An
// eliminated pose at the other end of a factor counts as known.
void Team::assemble(Blocks& s) const {
    s.g.setZero(s.rows);
    forEach(s.parts, [&](Part& p) {
        const Robot& r = robots[&p - s.parts.data()];
        MatX Y = MatX::Zero(p.size, r.own.L.cols());
        for (int i : r.own.vars) {
            const Variable& v = vars[i];
            const auto Ad = v.Ad.topLeftCorner(v.dim(), v.dim());
            Y.middleRows(s.blocks[v.block].row - p.row, v.dim()) += Ad.transpose() * r.own.L.middleRows(v.row, v.dim());
        }
        p.H.setZero(p.size, p.size);
        for (int i : r.own.vars) {
            const Variable& v = vars[i];
            const auto Ad = v.Ad.topLeftCorner(v.dim(), v.dim());
            p.H.middleCols(s.blocks[v.block].row - p.row, v.dim()) += Y.middleCols(v.row, v.dim()) * Ad;
        }
        for (int i : r.active) {
            const Variable& v = vars[i];
            Block& b = s.blocks[v.block];
            Gaussian u{v.prior.L};
            for (int id : v.factors) {
                const Factor& f = factors[id];
                if (!f.shared) continue;
                const int k = f.var[1] == i;
                const Variable& o = vars[f.var[1 - k]];
                const Mat3 A = k ? Mat3(f.link.transpose()) : f.link;
                u.L += f.end[k].L;
                u.e += (f.end[k].e - f.end[k].L * v.mu) - (f.message[k].e - f.message[k].L * v.mu) - A * o.mu;
                if (!f.fixed) b.links.try_emplace(o.block, Mat3::Zero()).first->second += v.Ad.transpose() * A * o.Ad;
            }
            const Mat3 D = v.Ad.transpose() * u.L * v.Ad;
            p.H.block(b.row - p.row, b.row - p.row, b.dim, b.dim) += D.topLeftCorner(b.dim, b.dim);
            s.g.segment(b.row, b.dim) += (v.Ad.transpose() * u.e).head(b.dim);
        }
        for (int i = p.first; i < p.last; ++i) s.blocks[i].inverse = s.inner(s.blocks[i], s.blocks[i]).inverse();
    });
}

// Solve for the unknowns of the team, correct the single blocks by one round of messages, and solve for the team again
// together with the length of the step d of the blocks.
void Team::coarse() {
    Blocks s = divide();
    assemble(s);
    if (s.g.norm() == 0) return;   // the robots share nothing yet
    const Eigen::LLT<MatX> cholesky(s.reduced());
    VecX shift = s.spread(cholesky.solve(s.gather(s.g)));
    const VecX r = s.g - s.apply(shift), d = s.relax(r), Hd = s.apply(d), v = s.gather(Hd), w = cholesky.solve(v);
    shift += d.dot(r) / (d.dot(Hd) - v.dot(w)) * (d - s.spread(w));
    for (const Robot& robot : robots)
        for (int i : robot.active) {
            const Block& b = s.blocks[vars[i].block];
            Vec3 u = Vec3::Zero();
            u.head(b.dim) = shift.segment(b.row, b.dim);
            vars[i].shift = vars[i].Ad * u;
        }
}

}  // namespace tellus
