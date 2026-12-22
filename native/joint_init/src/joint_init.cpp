// GeoVINS V3 joint initialisation (paper Eq. 36) in C++ with Ceres automatic differentiation.
//
// Same problem, seeds, outer loop and outputs as the original Python joint-initialisation solver:
// - IMU midpoint preintegration with the bias Jacobian by forward differences (eps 1e-5) and the 9x9 covariance
//   propagation of joint_init_online.py, re-integrated about the current bias in each of three outer rounds;
// - residual = IMU (9 per keyframe pair, whitened), pixel reprojection of the map landmarks, map-landmark position
//   (sigma map), optional bias prior b/sigma_b and optional zero-velocity prior v_k/sigma_v (off by default);
// - velocity seed Eq. 31-35 with zero bias; variables are local offsets from the PnP seeds (rotation vector on the
//   right, position, velocity per keyframe; one shared bias; landmark offsets from the map coordinates);
// - covariance: pseudo-inverse of J^T J from the SVD of the Jacobian at the solution, bias standard-deviation cap,
//   endpoint transform T by forward differences (eps 1e-6), exactly as the Python solver.
// Differences: the Jacobian is exact (automatic differentiation) instead of MINPACK forward differences, and the
// least-squares solver is Ceres Levenberg-Marquardt with a dense Schur complement on the landmark blocks.
//
// Input: a text file written by regain/joint_init.py (window, calibration, priors) and the attempt's imu.csv.
// Output directory: init.txt, initial_covariance.txt, bias.txt, joint_covariance.txt, joint_landmarks.txt, summary.json.
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>

using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat9 = Eigen::Matrix<double, 9, 9>;
using Mat96 = Eigen::Matrix<double, 9, 6>;

static Mat3 skew(const Vec3& v) {
  Mat3 S; S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0; return S;
}
static Mat3 expmap(const Vec3& phi) {
  const double a = phi.norm();
  if (a < 1e-12) return Mat3::Identity() + skew(phi);
  return Eigen::AngleAxisd(a, phi / a).toRotationMatrix();
}
static Vec3 logmap(const Mat3& R) {
  double aa[3]; Eigen::Matrix<double, 3, 3, Eigen::RowMajor> Rr = R;
  ceres::RotationMatrixToAngleAxis(ceres::RowMajorAdapter3x3(static_cast<const double*>(Rr.data())), aa); return Vec3(aa[0], aa[1], aa[2]);
}
static Mat3 right_jacobian(const Vec3& phi) {
  const double a = phi.norm(); const Mat3 A = skew(phi);
  if (a < 1e-7) return Mat3::Identity() - A / 2 + A * A / 6;
  return Mat3::Identity() - (1 - std::cos(a)) / (a * a) * A + (a - std::sin(a)) / (a * a * a) * A * A;
}

struct Imu {
  std::vector<double> t; std::vector<std::array<double, 3>> w, a;
  double interp(const std::vector<std::array<double, 3>>& f, int axis, double x) const {   // numpy.interp
    if (x <= t.front()) return f.front()[axis];
    if (x >= t.back()) return f.back()[axis];
    const size_t hi = std::upper_bound(t.begin(), t.end(), x) - t.begin(); const size_t lo = hi - 1;
    const double u = (x - t[lo]) / (t[hi] - t[lo]); return f[lo][axis] + u * (f[hi][axis] - f[lo][axis]);
  }
  // Midpoint grid between two times (joint_init_online.Imu.samples).
  void samples(double start, double end, const Vec3& bg, const Vec3& ba, std::vector<double>& dt, std::vector<Vec3>& wm, std::vector<Vec3>& am) const {
    const size_t lo = std::upper_bound(t.begin(), t.end(), start) - t.begin();
    const size_t hi = std::lower_bound(t.begin(), t.end(), end) - t.begin();
    std::vector<double> grid; grid.push_back(start);
    for (size_t k = lo; k < hi; k++) grid.push_back(t[k]);
    grid.push_back(end); dt.clear(); wm.clear(); am.clear();
    for (size_t k = 0; k + 1 < grid.size(); k++) {
      const double mid = (grid[k] + grid[k + 1]) / 2; dt.push_back(grid[k + 1] - grid[k]);
      wm.push_back(Vec3(interp(w, 0, mid), interp(w, 1, mid), interp(w, 2, mid)) - bg);
      am.push_back(Vec3(interp(a, 0, mid), interp(a, 1, mid), interp(a, 2, mid)) - ba);
    }
  }
};

static void integrate(const Imu& imu, double start, double end, const Vec3& bg, const Vec3& ba, Mat3& R, Vec3& p, Vec3& v) {
  std::vector<double> dt; std::vector<Vec3> wm, am; imu.samples(start, end, bg, ba, dt, wm, am);
  R.setIdentity(); p.setZero(); v.setZero();
  for (size_t k = 0; k < dt.size(); k++) {
    const Mat3 half = expmap(wm[k] * dt[k] / 2), full = expmap(wm[k] * dt[k]);
    const Vec3 ar = R * half * am[k]; p += v * dt[k] + .5 * ar * dt[k] * dt[k]; v += ar * dt[k]; R = R * full;
  }
}

static Mat9 integrate_covariance(const Imu& imu, double start, double end, const Vec3& bg, const Vec3& ba, double sw, double sa) {
  std::vector<double> dt; std::vector<Vec3> wm, am; imu.samples(start, end, bg, ba, dt, wm, am);
  Mat3 R = Mat3::Identity(); Mat9 C = Mat9::Zero();
  for (size_t k = 0; k < dt.size(); k++) {
    const double d = dt[k]; const Mat3 half = expmap(wm[k] * d / 2), step = half * half, Rh = R * half;
    const Mat3 A = -Rh * skew(am[k]) * half.transpose(), B = -Rh * skew(am[k]) * right_jacobian(wm[k] * d / 2) * d / 2;
    Mat9 F = Mat9::Identity(); F.block<3, 3>(0, 0) = step.transpose(); F.block<3, 3>(3, 0) = .5 * d * d * A; F.block<3, 3>(6, 0) = d * A;
    F.block<3, 3>(3, 6) = Mat3::Identity() * d;
    Eigen::Matrix<double, 9, 6> G = Eigen::Matrix<double, 9, 6>::Zero(); G.block<3, 3>(0, 0) = right_jacobian(wm[k] * d) * d;
    G.block<3, 3>(3, 0) = .5 * d * d * B; G.block<3, 3>(6, 0) = d * B; G.block<3, 3>(3, 3) = .5 * Rh * d * d; G.block<3, 3>(6, 3) = Rh * d;
    Vec6 q; q << Vec3::Constant(sw * sw / d), Vec3::Constant(sa * sa / d);
    C = F * C * F.transpose() + G * q.asDiagonal() * G.transpose(); R = R * step;
  }
  return (C + C.transpose()) / 2;
}

struct Pre { Mat3 dR; Vec3 dp, dv; Mat96 J; Mat9 W; };

static Pre preintegrate(const Imu& imu, double lo, double hi, const Vec6& bc, double sw, double sa) {
  Pre r; integrate(imu, lo, hi, bc.head<3>(), bc.tail<3>(), r.dR, r.dp, r.dv); const double eps = 1e-5;
  for (int j = 0; j < 6; j++) {
    Vec6 b = bc; b[j] += eps; Mat3 rr; Vec3 pp, vv; integrate(imu, lo, hi, b.head<3>(), b.tail<3>(), rr, pp, vv);
    r.J.block<3, 1>(0, j) = logmap(r.dR.transpose() * rr) / eps; r.J.block<3, 1>(3, j) = (pp - r.dp) / eps; r.J.block<3, 1>(6, j) = (vv - r.dv) / eps;
  }
  const Mat9 C = integrate_covariance(imu, lo, hi, bc.head<3>(), bc.tail<3>(), sw, sa);
  Eigen::LLT<Mat9> llt(C);
  if (llt.info() != Eigen::Success) throw std::runtime_error("LinAlgError('Matrix is not positive definite')");
  Mat9 L = llt.matrixL(); r.W = L.inverse(); return r;
}

// ------------------------------------------------------------------------------------------------ residuals
template <typename T> static void exp_rm(const T* phi, T* R) {   // row-major rotation from a rotation vector
  ceres::AngleAxisToRotationMatrix(phi, ceres::RowMajorAdapter3x3(R));
}
template <typename T> static void mul(const T* A, const T* B, T* C) {   // 3x3 row-major C = A B
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { C[3 * i + j] = T(0); for (int k = 0; k < 3; k++) C[3 * i + j] += A[3 * i + k] * B[3 * k + j]; }
}
template <typename T> static void cst(const Mat3& M, T* out) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) out[3 * i + j] = T(M(i, j)); }

struct ImuResidual {
  Mat3 Rsi, Rsj; Vec3 psi, psj, vsi, vsj; Pre pre; double dt; Vec3 g; Vec6 bc;
  template <typename T> bool operator()(const T* zi, const T* zj, const T* b, T* res) const {
    T Ei[9], Ej[9], Rs[9], Ri[9], Rj[9]; exp_rm(zi, Ei); exp_rm(zj, Ej);
    cst(Rsi, Rs); mul(Rs, Ei, Ri); cst(Rsj, Rs); mul(Rs, Ej, Rj);
    T pi[3], pj[3], vi[3], vj[3];
    for (int k = 0; k < 3; k++) { pi[k] = psi[k] + zi[3 + k]; pj[k] = psj[k] + zj[3 + k]; vi[k] = vsi[k] + zi[6 + k]; vj[k] = vsj[k] + zj[6 + k]; }
    T db[9];
    for (int r = 0; r < 9; r++) { db[r] = T(0); for (int c = 0; c < 6; c++) db[r] += pre.J(r, c) * (b[c] - bc[c]); }
    T Edb[9], dR[9], corr[9]; exp_rm(db, Edb); cst(pre.dR, dR); mul(dR, Edb, corr);
    T A[9], M[9];   // A = corr^T Ri^T, M = A Rj
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { A[3 * i + j] = T(0); for (int k = 0; k < 3; k++) A[3 * i + j] += corr[3 * k + i] * Ri[3 * j + k]; }
    mul(A, Rj, M);
    T err[9]; ceres::RotationMatrixToAngleAxis(ceres::RowMajorAdapter3x3((const T*)M), err);
    T dp[3], dv[3];
    for (int k = 0; k < 3; k++) {
      dp[k] = pj[k] - pi[k] - vi[k] * dt - T(.5 * g[k] * dt * dt); dv[k] = vj[k] - vi[k] - T(g[k] * dt);
    }
    for (int i = 0; i < 3; i++) {   // Ri^T x
      T sp = T(0), sv = T(0); for (int k = 0; k < 3; k++) { sp += Ri[3 * k + i] * dp[k]; sv += Ri[3 * k + i] * dv[k]; }
      err[3 + i] = sp - pre.dp[i] - db[3 + i]; err[6 + i] = sv - pre.dv[i] - db[6 + i];
    }
    for (int r = 0; r < 9; r++) { res[r] = T(0); for (int c = 0; c < 9; c++) res[r] += pre.W(r, c) * err[c]; }
    return true;
  }
};

struct ReprojResidual {
  Mat3 Rs; Vec3 ps, map; Mat3 eR; Vec3 et; double fx, fy, cx, cy, u, v, sigma;
  template <typename T> bool operator()(const T* z, const T* l, T* res) const {
    T E[9], S[9], R[9]; exp_rm(z, E); cst(Rs, S); mul(S, E, R);
    T d[3], q[3], pc[3];
    for (int k = 0; k < 3; k++) d[k] = (map[k] + l[k]) - (ps[k] + z[3 + k]);
    for (int i = 0; i < 3; i++) { q[i] = T(0); for (int k = 0; k < 3; k++) q[i] += R[3 * k + i] * d[k]; }
    for (int i = 0; i < 3; i++) { pc[i] = T(et[i]); for (int k = 0; k < 3; k++) pc[i] += eR(i, k) * q[k]; }
    const T depth = pc[2] < T(.01) ? T(.01) : pc[2];
    res[0] = (pc[0] / depth * fx + cx - u) / sigma; res[1] = (pc[1] / depth * fy + cy - v) / sigma; return true;
  }
};

struct ScaledResidual {   // x / sigma for a block (map landmark offsets, bias prior)
  std::vector<double> sigma;
  template <typename T> bool operator()(const T* x, T* res) const { for (size_t k = 0; k < sigma.size(); k++) res[k] = x[k] / sigma[k]; return true; }
};

struct VelocityPrior {   // (vseed + z_vel) / sigma_v
  Vec3 vs; double sigma;
  template <typename T> bool operator()(const T* z, T* res) const { for (int k = 0; k < 3; k++) res[k] = (vs[k] + z[6 + k]) / sigma; return true; }
};

// ------------------------------------------------------------------------------------------------ problem
struct Obs { int frame, land; double u, v; };
struct Input {
  double fx, fy, cx, cy, width; Eigen::Matrix4d Tci; double sw, sa, gravity; Vec3 map_sigma; double pixel_sigma;
  bool use_bias_prior = false; Vec6 bias_prior; bool use_vel_prior = false; double vel_prior = 0;
  std::vector<long long> frames; std::vector<double> times; std::vector<Mat3> Rs; std::vector<Vec3> ps;
  std::vector<long long> ids; std::vector<Vec3> maps; std::vector<Obs> obs;
};

static Input read_input(const std::string& path) {
  std::ifstream f(path); if (!f) throw std::runtime_error("cannot read " + path);
  Input in; std::string tag; f >> tag; if (tag != "GEOVINS_JOINT_INPUT") throw std::runtime_error("bad input header");
  int version; f >> version >> in.fx >> in.fy >> in.cx >> in.cy >> in.width;
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) f >> in.Tci(i, j);
  f >> in.sw >> in.sa >> in.gravity >> in.map_sigma[0] >> in.map_sigma[1] >> in.map_sigma[2] >> in.pixel_sigma;
  double sg, sacc, sv; f >> sg >> sacc >> sv;
  if (sg > 0 && sacc > 0) { in.use_bias_prior = true; in.bias_prior << Vec3::Constant(sg), Vec3::Constant(sacc); }
  if (sv > 0) { in.use_vel_prior = true; in.vel_prior = sv; }
  int n; f >> n; std::map<long long, int> index;
  for (int i = 0; i < n; i++) {
    long long frame; double t; Eigen::Matrix<double, 3, 3, Eigen::RowMajor> RIE; Vec3 p; int nobs;
    f >> frame >> t; for (int k = 0; k < 9; k++) f >> RIE.data()[k]; f >> p[0] >> p[1] >> p[2] >> nobs;
    in.frames.push_back(frame); in.times.push_back(t); in.Rs.push_back(RIE.transpose()); in.ps.push_back(p);
    for (int o = 0; o < nobs; o++) {
      long long id; double u, v; Vec3 e; f >> id >> u >> v >> e[0] >> e[1] >> e[2];
      auto it = index.find(id);
      if (it == index.end()) { it = index.emplace(id, (int)in.maps.size()).first; in.ids.push_back(id); in.maps.push_back(e); }
      in.obs.push_back({i, it->second, u, v});
    }
  }
  if (!f) throw std::runtime_error("truncated input");
  return in;
}

static Imu read_imu(const std::string& path) {
  std::ifstream f(path); if (!f) throw std::runtime_error("cannot read " + path);
  Imu imu; std::string line; std::getline(f, line);
  while (std::getline(f, line)) {
    if (line.empty()) continue; std::replace(line.begin(), line.end(), ',', ' '); std::istringstream s(line);
    double t; std::array<double, 3> w{}, a{}; s >> t >> w[0] >> w[1] >> w[2] >> a[0] >> a[1] >> a[2];
    if (!s) throw std::runtime_error("bad imu line"); imu.t.push_back(t); imu.w.push_back(w); imu.a.push_back(a);
  }
  if (imu.t.size() < 2) throw std::runtime_error("imu log too short");
  return imu;
}

static std::string num(double x) { std::ostringstream s; s << std::setprecision(17) << x; return std::isfinite(x) ? s.str() : std::string("null"); }
static std::string vec(const double* x, int n) { std::string s = "["; for (int i = 0; i < n; i++) s += (i ? ", " : "") + num(x[i]); return s + "]"; }
static void savetxt(const std::string& path, const Eigen::MatrixXd& M) {   // numpy.savetxt default format
  FILE* f = std::fopen(path.c_str(), "w"); if (!f) throw std::runtime_error("cannot write " + path);
  for (int i = 0; i < M.rows(); i++) { for (int j = 0; j < M.cols(); j++) std::fprintf(f, j ? " %.18e" : "%.18e", M(i, j)); std::fprintf(f, "\n"); }
  std::fclose(f);
}

int main(int argc, char** argv) {
  if (argc != 4) { std::cerr << "usage: joint_init_cpp INPUT.txt IMU.csv OUT_DIR\n"; return 2; }
  const std::string out = argv[3];
  try {
    const auto t0 = std::chrono::steady_clock::now();
    const Input in = read_input(argv[1]); const Imu imu = read_imu(argv[2]);
    const int n = (int)in.times.size(), m = (int)in.maps.size();
    if (n < 2) throw std::runtime_error("ValueError('need at least two increasing keyframes')");
    for (int i = 1; i < n; i++) if (in.times[i] <= in.times[i - 1]) throw std::runtime_error("ValueError('need at least two increasing keyframes')");
    const Vec3 g(0, 0, -in.gravity); const Mat3 eR = in.Tci.block<3, 3>(0, 0); const Vec3 et = in.Tci.block<3, 1>(0, 3);
    // Velocity seed, Eq. 31-35 with zero bias.
    std::vector<Vec3> vs(n); { Vec3 num3 = Vec3::Zero(); double den = 0; std::vector<std::pair<double, Vec3>> betas;
      for (int j = 1; j < n; j++) {
        Mat3 R; Vec3 alpha, beta; integrate(imu, in.times[0], in.times[j], Vec3::Zero(), Vec3::Zero(), R, alpha, beta);
        const double dt = in.times[j] - in.times[0]; const Vec3 rhs = in.ps[j] - in.ps[0] - .5 * g * dt * dt - in.Rs[0] * alpha;
        num3 += dt * rhs; den += dt * dt; betas.push_back({dt, beta});
      }
      vs[0] = num3 / den; for (int j = 1; j < n; j++) vs[j] = vs[0] + g * betas[j - 1].first + in.Rs[0] * betas[j - 1].second; }
    // Parameters: z_k (rotation, position, velocity offsets), shared bias, landmark offsets.
    std::vector<std::array<double, 9>> z(n); for (auto& b : z) b.fill(0.);
    std::array<double, 6> bias{}; std::vector<std::array<double, 3>> land(m); for (auto& l : land) l.fill(0.);
    const int nv = 9 * n + 6 + 3 * m;
    auto build = [&](ceres::Problem& problem, const Vec6& bc) {
      for (int i = 0; i + 1 < n; i++) {
        auto* r = new ImuResidual{in.Rs[i], in.Rs[i + 1], in.ps[i], in.ps[i + 1], vs[i], vs[i + 1],
                                  preintegrate(imu, in.times[i], in.times[i + 1], bc, in.sw, in.sa), in.times[i + 1] - in.times[i], g, bc};
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<ImuResidual, 9, 9, 9, 6>(r), nullptr, z[i].data(), z[i + 1].data(), bias.data());
      }
      for (const Obs& o : in.obs) {
        auto* r = new ReprojResidual{in.Rs[o.frame], in.ps[o.frame], in.maps[o.land], eR, et, in.fx, in.fy, in.cx, in.cy, o.u, o.v, in.pixel_sigma};
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<ReprojResidual, 2, 9, 3>(r), nullptr, z[o.frame].data(), land[o.land].data());
      }
      for (int j = 0; j < m; j++)
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<ScaledResidual, 3, 3>(new ScaledResidual{{in.map_sigma[0], in.map_sigma[1], in.map_sigma[2]}}), nullptr, land[j].data());
      if (in.use_bias_prior)
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<ScaledResidual, 6, 6>(new ScaledResidual{std::vector<double>(in.bias_prior.data(), in.bias_prior.data() + 6)}), nullptr, bias.data());
      if (in.use_vel_prior)
        for (int i = 0; i < n; i++) problem.AddResidualBlock(new ceres::AutoDiffCostFunction<VelocityPrior, 3, 9>(new VelocityPrior{vs[i], in.vel_prior}), nullptr, z[i].data());
    };
    std::vector<ceres::Solver::Summary> rounds; double initial_cost = 0; int residual_rows = 0; Vec6 bc_last = Vec6::Zero();
    for (int outer = 0; outer < 3; outer++) {
      Vec6 bc; for (int k = 0; k < 6; k++) bc[k] = bias[k];
      bc_last = bc;
      ceres::Problem problem; build(problem, bc);
      if (outer == 0) { double c; problem.Evaluate(ceres::Problem::EvaluateOptions(), &c, nullptr, nullptr, nullptr); initial_cost = c; residual_rows = problem.NumResiduals(); }
      ceres::Solver::Options opt; opt.minimizer_type = ceres::TRUST_REGION; opt.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
      opt.linear_solver_type = ceres::DENSE_SCHUR; opt.max_num_iterations = 500; opt.function_tolerance = 1e-12; opt.parameter_tolerance = 1e-12;
      opt.gradient_tolerance = 1e-12; opt.num_threads = 1; opt.logging_type = ceres::SILENT;
      ceres::Solver::Summary s; ceres::Solve(opt, &problem, &s); rounds.push_back(s);
    }
    const ceres::Solver::Summary& last = rounds.back();
    if (last.termination_type == ceres::FAILURE || !last.IsSolutionUsable()) throw std::runtime_error("RuntimeError('joint refinement did not converge')");
    // Jacobian at the solution in the Python variable order, with the bias centre of the last round (as fit.jac).
    ceres::Problem problem; build(problem, bc_last);
    ceres::Problem::EvaluateOptions eo; for (int i = 0; i < n; i++) eo.parameter_blocks.push_back(z[i].data());
    eo.parameter_blocks.push_back(bias.data()); for (int j = 0; j < m; j++) eo.parameter_blocks.push_back(land[j].data());
    double final_cost; ceres::CRSMatrix crs; problem.Evaluate(eo, &final_cost, nullptr, nullptr, &crs);
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(crs.num_rows, crs.num_cols);
    for (int r = 0; r < crs.num_rows; r++) for (int k = crs.rows[r]; k < crs.rows[r + 1]; k++) J(r, crs.cols[k]) = crs.values[k];
    Eigen::BDCSVD<Eigen::MatrixXd> svd(J, Eigen::ComputeThinV); const Eigen::VectorXd s = svd.singularValues();
    int rank = 0; Eigen::VectorXd inv2 = Eigen::VectorXd::Zero(s.size());
    for (int k = 0; k < s.size(); k++) if (s[k] > s[0] * 1e-10) { rank++; inv2[k] = 1. / (s[k] * s[k]); }
    Eigen::MatrixXd Cov = svd.matrixV() * inv2.asDiagonal() * svd.matrixV().transpose();
    const int bidx = 9 * n, lidx = bidx + 6; const double cap[6] = {.05, .05, .05, .5, .5, .5};
    double raw_sigma[6], factor[6]; Eigen::VectorXd scale = Eigen::VectorXd::Ones(nv); bool capped[6];
    for (int k = 0; k < 6; k++) {
      raw_sigma[k] = std::sqrt(std::max(Cov(bidx + k, bidx + k), 0.)); factor[k] = std::min(1., cap[k] / std::max(raw_sigma[k], 1e-300));
      scale[bidx + k] = factor[k]; capped[k] = factor[k] < 1.;
    }
    Cov = scale.asDiagonal() * Cov * scale.asDiagonal();
    // Unpack the solution and the endpoint transform T (forward differences, eps 1e-6).
    std::vector<double> x(nv);
    for (int i = 0; i < n; i++) for (int k = 0; k < 9; k++) x[9 * i + k] = z[i][k];
    for (int k = 0; k < 6; k++) x[bidx + k] = bias[k];
    for (int j = 0; j < m; j++) for (int k = 0; k < 3; k++) x[lidx + 3 * j + k] = land[j][k];
    auto unpack_end = [&](const std::vector<double>& xx, Mat3& R, Vec3& p, Vec3& v, Vec6& b) {
      const int i = n - 1; R = in.Rs[i] * expmap(Vec3(xx[9 * i], xx[9 * i + 1], xx[9 * i + 2]));
      p = in.ps[i] + Vec3(xx[9 * i + 3], xx[9 * i + 4], xx[9 * i + 5]); v = vs[i] + Vec3(xx[9 * i + 6], xx[9 * i + 7], xx[9 * i + 8]);
      for (int k = 0; k < 6; k++) b[k] = xx[bidx + k];
    };
    Mat3 Rend; Vec3 pend, vend; Vec6 bend; unpack_end(x, Rend, pend, vend, bend);
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(15, nv); const double eps = 1e-6;
    std::vector<int> cols; for (int k = 9 * (n - 1); k < 9 * n; k++) cols.push_back(k); for (int k = bidx; k < lidx; k++) cols.push_back(k);
    for (int c : cols) {
      std::vector<double> xx = x; xx[c] += eps; Mat3 RR; Vec3 pp, vv; Vec6 bb; unpack_end(xx, RR, pp, vv, bb);
      Eigen::Matrix<double, 15, 1> col; col << -logmap(RR.transpose() * Rend), pp - pend, vv - vend, bb - bend; T.col(c) = col / eps;
    }
    Eigen::MatrixXd Tall = Eigen::MatrixXd::Zero(15 + 3 * m, nv); Tall.topRows(15) = T; Tall.block(15, lidx, 3 * m, 3 * m).setIdentity();
    const Eigen::MatrixXd P = T * Cov * T.transpose();
    // Outputs (formats of joint_init_online_v2.py).
    if (mkdir(out.c_str(), 0775) != 0) throw std::runtime_error("FileExistsError('" + out + "')");
    savetxt(out + "/joint_covariance.txt", Tall * Cov * Tall.transpose());
    { std::ofstream f(out + "/joint_landmarks.txt"); f << m << "\n" << std::setprecision(17);
      for (int j = 0; j < m; j++) { const Vec3 L = in.maps[j] + Vec3(land[j][0], land[j][1], land[j][2]); f << in.ids[j] << " " << L[0] << " " << L[1] << " " << L[2] << "\n"; } }
    savetxt(out + "/initial_covariance.txt", P);
    Eigen::MatrixXd brow(1, 6); for (int k = 0; k < 6; k++) brow(0, k) = bend[k]; savetxt(out + "/bias.txt", brow);
    Eigen::MatrixXd init(1, 20); const Mat3 RT = Rend.transpose();
    init(0, 0) = in.times.back(); init(0, 1) = in.fx; init(0, 2) = in.fy; init(0, 3) = in.cx; init(0, 4) = in.cy;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) init(0, 5 + 3 * i + j) = RT(i, j);
    for (int k = 0; k < 3; k++) { init(0, 14 + k) = pend[k]; init(0, 17 + k) = vend[k]; }
    savetxt(out + "/init.txt", init);
    double max_shift = 0; std::vector<Vec3> vfinal(n);
    for (int i = 0; i < n; i++) {
      max_shift = std::max(max_shift, Vec3(z[i][3], z[i][4], z[i][5]).norm()); vfinal[i] = vs[i] + Vec3(z[i][6], z[i][7], z[i][8]);
    }
    const double compute_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream js; js << "{\"success\": true, \"version\": \"geovins_v2\", \"solver\": \"ceres_cpp\", \"rounds\": [";
    for (size_t k = 0; k < rounds.size(); k++)
      js << (k ? ", " : "") << "{\"success\": " << (rounds[k].termination_type == ceres::CONVERGENCE ? "true" : "false") << ", \"cost\": " << num(rounds[k].final_cost)
         << ", \"nfev\": " << rounds[k].num_residual_evaluations << ", \"iterations\": " << rounds[k].iterations.size() << ", \"optimality\": null}";
    js << "], \"rank\": " << rank << ", \"variables\": " << nv << ", \"residuals\": " << residual_rows << ", \"keyframes\": " << n << ", \"landmarks\": " << m << ", \"frames\": [";
    for (int i = 0; i < n; i++) js << (i ? ", " : "") << in.frames[i];
    js << "], \"times\": " << vec(in.times.data(), n) << ", \"endpoint_time\": " << num(in.times.back()) << ", \"endpoint_frame\": " << in.frames.back()
       << ", \"window_s\": " << num(in.times.back() - in.times.front()) << ", \"initial_cost\": " << num(initial_cost) << ", \"final_cost\": " << num(final_cost)
       << ", \"endpoint_sigma_xy_m\": " << num(std::sqrt(P(3, 3) + P(4, 4))) << ", \"endpoint_sigma_z_m\": " << num(std::sqrt(P(5, 5)))
       << ", \"speed_end_m_s\": " << num(vend.norm()) << ", \"max_seed_shift_m\": " << num(max_shift) << ", \"pixel_sigma\": " << num(in.pixel_sigma)
       << ", \"map_sigma\": " << vec(in.map_sigma.data(), 3) << ", \"velocity_seed\": \"eq31_35_zero_bias\", \"velocity_seed_m_s\": [";
    for (int i = 0; i < n; i++) js << (i ? ", " : "") << vec(vs[i].data(), 3);
    js << "], \"velocity_final_m_s\": [";
    for (int i = 0; i < n; i++) js << (i ? ", " : "") << vec(vfinal[i].data(), 3);
    js << "], \"bias_prior\": " << (in.use_bias_prior ? vec(in.bias_prior.data(), 6) : std::string("null"))
       << ", \"velocity_prior_sigma\": " << (in.use_vel_prior ? num(in.vel_prior) : std::string("null"))
       << ", \"bias_gyro_rad_s\": " << vec(bend.data(), 3) << ", \"bias_accel_m_s2\": " << vec(bend.data() + 3, 3)
       << ", \"bias_sigma_raw\": " << vec(raw_sigma, 6) << ", \"bias_sigma_cap\": " << vec(cap, 6) << ", \"bias_sigma_cap_applied\": [";
    for (int k = 0; k < 6; k++) js << (k ? ", " : "") << (capped[k] ? "true" : "false");
    double bsf[6]; for (int k = 0; k < 6; k++) bsf[k] = std::sqrt(std::max(P(9 + k, 9 + k), 0.));
    js << "], \"bias_sigma_final\": " << vec(bsf, 6) << ", \"compute_s\": " << num(compute_s) << ", \"GT_read\": false}";
    std::ofstream(out + "/summary.json") << js.str();
    std::cout << js.str() << std::endl;
    return 0;
  } catch (const std::exception& e) {
    mkdir(out.c_str(), 0775); std::string msg = e.what(); std::string esc;
    for (char c : msg) { if (c == '"' || c == '\\') esc += '\\'; esc += c; }
    std::ofstream(out + "/failure.json") << "{\"error\": \"" << esc << "\"}";
    std::cout << "JOINT_FAILED " << msg << std::endl; return 1;
  }
}
