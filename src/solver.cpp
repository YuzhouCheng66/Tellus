// The fine level: every robot solves its own system exactly, with the messages of its shared factors as unary terms.
#include <algorithm>

#include "team.h"

namespace tellus {
namespace {

// Inverse of a lower triangular matrix, in place and by blocks.
void invertLower(Eigen::Ref<MatX> L) {
    const auto n = L.rows(), m = n / 2;
    if (n <= 16) {
        L = L.triangularView<Eigen::Lower>().solve(MatX::Identity(n, n)).eval();
        return;
    }
    auto A = L.topLeftCorner(m, m), D = L.bottomRightCorner(n - m, n - m);
    auto C = L.bottomLeftCorner(n - m, m);
    invertLower(A);
    invertLower(D);
    C = D.triangularView<Eigen::Lower>() * C;
    C = -C * A.triangularView<Eigen::Lower>();
}

// Odometry is linearised again only once one of its poses has moved by more than 1 cm or 0.01 rad.
bool stale(const Factor& f) {
    return f.kind != Factor::Odometry || std::max(f.moved[0].cwiseAbs().maxCoeff(), f.moved[1].cwiseAbs().maxCoeff()) > 0.01;
}

}  // namespace

// One time step: Gauss-Newton cycles of two solves with an exchange of beliefs between them. The coarse level runs in the
// last cycle.
void Team::optimise() {
    for (Robot& r : robots) {
        r.active.clear();
        r.own.vars.clear();
        for (const Copy& c : r.map) {
            if (c.var < 0) continue;
            vars[c.var].row = -1;
            r.active.push_back(c.var);
            if (c.seen > 0) r.own.vars.push_back(c.var);
        }
        r.active.insert(r.active.end(), r.poses.begin() + r.first, r.poses.end());
        r.own.vars.insert(r.own.vars.end(), r.poses.begin() + r.first, r.poses.end());
    }
    const auto solveAll = [&] { forEach(robots, [&](Robot& r) { solve(r); }); };
    for (int cycle = 1; cycle <= cfg.cycles; ++cycle) {
        forEach(factors, [&](Factor& f) { if (f.active && !f.fixed && stale(f)) linearise(f); });
        forEach(robots, [&](Robot& r) {
            r.own = assemble(r.own.vars, std::span(r.poses).subspan(r.first), r.prior);
            for (int v : r.active) vars[v].prior = prior(vars[v]);
        });
        solveAll();
        exchange(cfg.damping);
        solveAll();
        if (cfg.coarse && cycle == cfg.cycles && !lost()) {
            coarse();
            exchange(0);
            solveAll();
        }
        if (cfg.kernel > 0) forEach(factors, [&](Factor& f) { if (f.shared ? f.heard : f.active) reweight(f); });
        move();
    }
}

// The quadratic potential of a factor about the current estimates.
void Team::linearise(Factor& f) const {
    const Variable &a = vars[f.var[0]], &b = vars[f.var[1]];
    f.end[0] = f.end[1] = Gaussian{};
    f.link.setZero();
    f.moved[0] = f.moved[1] = Vec3::Zero();
    const auto add = [&f](const auto& Ja, const auto& Jb, const auto& weights, const auto& r) {
        const auto W = weights.asDiagonal();
        f.end[0].L += Ja.transpose() * W * Ja;
        f.end[1].L += Jb.transpose() * W * Jb;
        f.link += Ja.transpose() * W * Jb;
        f.end[0].e -= Ja.transpose() * W * r;
        f.end[1].e -= Jb.transpose() * W * r;
    };
    if (f.kind == Factor::Odometry) {
        const Pose d = a.x.inverse() * b.x;
        const Vec3 r = Log(f.motion.inverse() * d);
        const Mat3 Jb = dLog(r), Ja = -Jb * adjoint(d.inverse());
        add(Ja, Jb, Vec3(cfg.sigmaOdometry.cwiseAbs2().cwiseInverse()), r);
    } else if (f.kind == Factor::SameLandmark) {
        const Mat23 Ja = Mat23::Identity(), Jb = -Ja;
        add(Ja, Jb, Vec2(Vec2::Constant(1 / (cfg.sigmaSame * cfg.sigmaSame))), Vec2(a.x.t - b.x.t));
    }
    for (int k = 0; k < f.sights; ++k) {
        const Sight s = k ? sight(b.x, a.x, f.z[1]) : sight(a.x, b.x, f.z[0]);
        const Vec2 w = f.weight[k] * cfg.sigmaObservation.cwiseAbs2().cwiseInverse();
        k ? add(s.Jt, s.Jo, w, s.r) : add(s.Jo, s.Jt, w, s.r);
    }
}

Gaussian Team::prior(const Variable& v) const {
    const Vec3 u = Log(v.x.inverse() * v.anchor);
    const Mat3 J = v.landmark < 0 ? dLog(-u) : Mat3::Identity();
    const Mat3 JtW = J.transpose() * v.precision.asDiagonal();
    return {JtW * J, JtW * u};
}

// The system over some variables of a robot: the robot's own factors at the given poses and a prior of eliminated poses.
System Team::assemble(const std::vector<int>& ids, std::span<const int> poses, const System& prior) {
    int n = 0;
    for (int i : ids) {
        vars[i].row = n;
        n += vars[i].dim();
    }
    System s{ids, MatX::Zero(n, n), VecX::Zero(n)};
    for (int p : poses)
        for (int id : vars[p].factors) {
            const Factor& f = factors[id];
            if (f.shared || f.var[0] != p) continue;   // an odometry factor belongs to the older of its poses
            const int row[2] = {vars[p].row, vars[f.var[1]].row}, d = vars[f.var[1]].dim();
            s.L.block<3, 3>(row[0], row[0]) += f.end[0].L;
            s.L.block(row[0], row[1], 3, d) += f.link.leftCols(d);
            s.L.block(row[1], row[0], d, 3) += f.link.leftCols(d).transpose();
            s.L.block(row[1], row[1], d, d) += f.end[1].L.topLeftCorner(d, d);
            s.e.segment<3>(row[0]) += f.end[0].e;
            s.e.segment(row[1], d) += f.end[1].e.head(d);
        }
    std::vector<int> at;
    for (int i : prior.vars)
        for (int k = 0; k < vars[i].dim(); ++k) at.push_back(vars[i].row + k);
    s.L(at, at) += prior.L;
    s.e(at) += prior.e;
    return s;
}

VecX Team::stack(const std::vector<int>& ids, Vec3 Variable::*field) const {
    VecX out(3 * ids.size());
    int n = 0;
    for (int i : ids)
        for (int k = 0; k < vars[i].dim(); ++k) out(n++) = (vars[i].*field)(k);
    return out.head(n);
}

// The exact solution of a robot's system with the latest messages, as means and marginal covariances. With H = L L^T and
// X = L^-1, the blocks of the covariance X^T X are computed only where they are needed.
void Team::solve(Robot& r) {
    MatX& X = r.X;
    X = r.own.L;
    VecX e = r.own.e;
    for (int i : r.active) {
        Variable& v = vars[i];
        Gaussian u = v.prior;
        for (int f : v.factors)
            if (factors[f].shared) u = u + factors[f].message[factors[f].var[1] == i];
        if (v.row < 0) {
            v.belief = u;
            v.mu = u.L.inverse() * u.e;
            continue;
        }
        X.block(v.row, v.row, v.dim(), v.dim()) += u.L.topLeftCorner(v.dim(), v.dim());
        e.segment(v.row, v.dim()) += u.e.head(v.dim());
    }
    Eigen::LLT<Eigen::Ref<MatX>> cholesky(X);
    invertLower(X);
    X.triangularView<Eigen::StrictlyUpper>().setZero();
    e = X.transpose() * (X * e).eval();
    for (int i : r.own.vars) {
        Variable& v = vars[i];
        v.mu.head(v.dim()) = e.segment(v.row, v.dim());
        v.belief.L = covariance(v, v).inverse();
        v.belief.e = v.belief.L * v.mu;
    }
}

// The covariance of two variables of one robot. The unused dimension of a landmark counts as one of unit variance.
Mat3 Team::covariance(const Variable& a, const Variable& b) const {
    const MatX& X = robots[a.robot].X;
    const auto from = std::max(a.row, b.row), n = static_cast<int>(X.rows()) - from;
    Mat3 S = (&a == &b) * Mat3::Identity();
    S.topLeftCorner(a.dim(), b.dim()) =
        X.block(from, a.row, n, a.dim()).transpose().lazyProduct(X.block(from, b.row, n, b.dim()));
    return S;
}

// The message to end k: the potential times the cavity of the other end, with the other end marginalised out.
Gaussian Factor::to(int k, const Gaussian& cavity) const {
    const Gaussian other = end[1 - k] + cavity;
    const Mat3 B = k ? Mat3(link.transpose()) : link;
    const Mat3 K = B * other.L.inverse();
    return end[k] - Gaussian{K * B.transpose(), K * other.e};
}

// One round between robots. They exchange the beliefs of the variables at shared factors, and from these each end computes
// both messages. If the exchange is lost, both keep the last ones.
void Team::exchange(double damping) {
    for (Factor& f : factors) f.heard = f.active && f.shared && !f.fixed && !lost();
    forEach(factors, [&](Factor& f) {
        if (!f.heard) return;
        Gaussian cavity[2];
        for (int k = 0; k < 2; ++k) {
            const Variable& v = vars[f.var[k]];
            cavity[k] = v.belief - f.message[k];
            cavity[k].e += cavity[k].L * v.shift;
        }
        for (int k = 0; k < 2; ++k) f.message[k] = f.to(k, cavity[1 - k]) * (1 - damping) + f.message[k] * damping;
    });
}

// The robust kernel (dynamic covariance scaling) of the observations. Each is judged against the prediction made by the
// rest of the graph: the solution of the robot without it or, between robots, the cavities of both ends.
void Team::reweight(Factor& f) const {
    const Mat2 noise = cfg.sigmaObservation.cwiseAbs2().asDiagonal();
    for (int k = 0; k < f.sights; ++k) {
        const Variable &o = vars[f.var[k]], &t = vars[f.var[1 - k]];
        const Sight s = sight(o.x, t.x, f.z[k]);
        Vec2 e;
        Mat2 C;
        if (f.shared) {
            const Gaussian a = o.belief - f.message[k], b = t.belief - f.message[1 - k];
            const Mat3 A = a.L.inverse(), B = b.L.inverse();
            C = s.Jo * A * s.Jo.transpose() + s.Jt * B * s.Jt.transpose();
            e = s.r + s.Jo * (A * a.e) + s.Jt * (B * b.e);
        } else {
            const Mat2 M = s.Jo * covariance(o, t) * s.Jt.transpose();
            const Mat2 P = s.Jo * covariance(o, o) * s.Jo.transpose() + s.Jt * covariance(t, t) * s.Jt.transpose() + M +
                           M.transpose();
            const Mat2 G = (Mat2::Identity() - f.weight[k] * P * noise.inverse()).inverse();
            C = G * P;
            e = G * (s.r + s.Jo * o.mu + s.Jt * t.mu);
        }
        const double d2 = e.dot((noise + C).inverse() * e), w = 2 * cfg.kernel / (cfg.kernel + d2);
        f.weight[k] = w < 1 ? w * w : 1;
    }
}

// Move all estimates by the means of their beliefs and express every potential, message and prior about the new ones.
void Team::move() {
    forEach(factors, [&](Factor& f) {
        if (!f.active) return;
        const Vec3 &a = vars[f.var[0]].mu, &b = vars[f.var[1]].mu;
        f.moved[0] += a;
        f.moved[1] += b;
        f.end[0].e -= f.end[0].L * a + f.link * b;
        f.end[1].e -= f.end[1].L * b + f.link.transpose() * a;
        f.message[0].e -= f.message[0].L * a;
        f.message[1].e -= f.message[1].L * b;
    });
    forEach(robots, [&](Robot& r) {
        r.prior.e -= r.prior.L * stack(r.prior.vars, &Variable::mu);
        for (int i : r.active) {
            Variable& v = vars[i];
            v.x = v.x * Exp(v.mu);
            v.moved += v.mu;
            v.mu.setZero();
            v.shift.setZero();
        }
    });
}

}  // namespace tellus
