// SE(2) and the range-bearing sensor.
//
// Increments act on the right, x <- x Exp(u) with u = (x, y, heading). A landmark is stored as a pose whose rotation
// stays the identity. Every variable then has three dimensions, of which a landmark uses the first two.
#pragma once
#include <Eigen/Dense>
#include <cmath>

namespace tellus {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Mat2 = Eigen::Matrix2d;
using Mat3 = Eigen::Matrix3d;
using Mat23 = Eigen::Matrix<double, 2, 3>;
using VecX = Eigen::VectorXd;
using MatX = Eigen::MatrixXd;

inline Mat2 rotation(double a) { return Eigen::Rotation2Dd(a).toRotationMatrix(); }
inline Vec2 perp(const Vec2& v) { return {-v.y(), v.x()}; }
inline double wrap(double a) { return std::remainder(a, 2 * M_PI); }
inline double sinc(double a) { return a == 0 ? 1 : std::sin(a) / a; }

struct Pose {
    Mat2 R = Mat2::Identity();
    Vec2 t = Vec2::Zero();

    Pose() = default;
    Pose(const Mat2& R, const Vec2& t) : R(R), t(t) {}
    Pose(double x, double y, double a) : R(rotation(a)), t(x, y) {}
    explicit Pose(const Vec2& t) : t(t) {}

    double angle() const { return std::atan2(R(1, 0), R(0, 0)); }
    Pose inverse() const { return {R.transpose(), -(R.transpose() * t)}; }
    Pose operator*(const Pose& b) const { return {R * b.R, t + R * b.t}; }
    Vec2 operator*(const Vec2& p) const { return t + R * p; }
};

inline Pose Exp(const Vec3& u) {
    const double h = u(2) / 2;
    return {rotation(u(2)), sinc(u(2)) * u.head<2>() + std::sin(h) * sinc(h) * perp(u.head<2>())};
}

inline Vec3 Log(const Pose& x) {
    const double a = x.angle(), h = a / 2;
    Vec3 u;
    u << std::cos(h) / sinc(h) * x.t - h * perp(x.t), a;
    return u;
}

// The derivative of Log(x Exp(v)) by v at zero, for u = Log(x): the inverse of the right Jacobian.
inline Mat3 dLog(const Vec3& u) {
    const double a = u(2), k = std::abs(a) < 1e-4 ? 1.0 / 12 : (1 - std::cos(a / 2) / sinc(a / 2)) / (a * a);
    Mat3 ad;
    ad << 0, -a, u(1), a, 0, -u(0), 0, 0, 0;
    return Mat3::Identity() + 0.5 * ad + k * ad * ad;
}

// x Exp(u) = Exp(adjoint(x) u) x
inline Mat3 adjoint(const Pose& x) {
    Mat3 A = Mat3::Identity();
    A.topLeftCorner<2, 2>() = x.R;
    A.topRightCorner<2, 1>() = -perp(x.t);
    return A;
}

inline Vec2 toPolar(const Vec2& p) { return {p.norm(), std::atan2(p.y(), p.x())}; }
inline Vec2 toPoint(const Vec2& z) { return {z(0) * std::cos(z(1)), z(0) * std::sin(z(1))}; }

// The residual of an observation z = (range, bearing) and its derivatives by the increments of observer and target.
struct Sight {
    Vec2 r;
    Mat23 Jo, Jt;
};

inline Sight sight(const Pose& observer, const Pose& target, const Vec2& z) {
    const Vec2 p = observer.R.transpose() * (target.t - observer.t);
    const double d = p.norm();
    Mat2 J;
    J << p.x() / d, p.y() / d, -p.y() / (d * d), p.x() / (d * d);
    Sight s;
    s.r = toPolar(p) - z;
    s.r(1) = wrap(s.r(1));
    s.Jo << -J, -J * perp(p);
    s.Jt << J * observer.R.transpose() * target.R, Vec2::Zero();
    return s;
}

}  // namespace tellus
