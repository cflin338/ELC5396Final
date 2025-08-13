// L1L2_ADMM_clean.cpp
// C++17 - Minimal L1/L2 ADMM reconstruction returning only the reconstruction.
// Replace IdentityProjection with your real forward/backprojector.

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <limits>
#include <iostream>
#include <memory>

struct ProjectionOperator {
    // forward: y = R * x  (x length = N*N)
    virtual std::vector<double> apply(const std::vector<double>& x) const = 0;
    // adjoint: x = R' * y  (y length = projections_size)
    virtual std::vector<double> adjoint(const std::vector<double>& y) const = 0;
    virtual ~ProjectionOperator() = default;
};

// ---------- helpers ----------
inline int idx(int r, int c, int N) { return r * N + c; }

static inline std::vector<double> Dx(const std::vector<double>& u, int N) {
    std::vector<double> d(N * N);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            int cn = (c + 1) % N;
            d[idx(r, c, N)] = u[idx(r, cn, N)] - u[idx(r, c, N)];
        }
    }
    return d;
}

static inline std::vector<double> Dxt(const std::vector<double>& u, int N) {
    std::vector<double> d(N * N, 0.0);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N - 1; ++c) {
            d[idx(r, c, N)] = u[idx(r, c, N)] - u[idx(r, c + 1, N)];
        }
        d[idx(r, N - 1, N)] = u[idx(r, N - 1, N)] - u[idx(r, 0, N)];
    }
    return d;
}

static inline std::vector<double> Dy(const std::vector<double>& u, int N) {
    std::vector<double> d(N * N);
    for (int r = 0; r < N; ++r) {
        int rn = (r + 1) % N;
        for (int c = 0; c < N; ++c) {
            d[idx(r, c, N)] = u[idx(rn, c, N)] - u[idx(r, c, N)];
        }
    }
    return d;
}

static inline std::vector<double> Dyt(const std::vector<double>& u, int N) {
    std::vector<double> d(N * N, 0.0);
    for (int r = 0; r < N - 1; ++r) {
        for (int c = 0; c < N; ++c) {
            d[idx(r, c, N)] = u[idx(r, c, N)] - u[idx(r + 1, c, N)];
        }
    }
    for (int c = 0; c < N; ++c) {
        d[idx(N - 1, c, N)] = u[idx(N - 1, c, N)] - u[idx(0, c, N)];
    }
    return d;
}

static inline void shrink_inplace(std::vector<double>& out, const std::vector<double>& s, double lambda) {
    size_t L = s.size();
    out.resize(L);
    for (size_t i = 0; i < L; ++i) {
        double a = std::fabs(s[i]) - lambda;
        if (a < 0.0) a = 0.0;
        out[i] = (s[i] >= 0.0) ? a : -a;
    }
}

static inline double norm2sq(const std::vector<double>& v) {
    return std::inner_product(v.begin(), v.end(), v.begin(), 0.0);
}

static inline double norm1(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += std::fabs(x);
    return s;
}

// Laplacian via Dxt(Dx) + Dyt(Dy)
static inline std::vector<double> laplacian(const std::vector<double>& u, int N) {
    std::vector<double> dx = Dx(u, N);
    std::vector<double> dy = Dy(u, N);
    std::vector<double> dxt = Dxt(dx, N);
    std::vector<double> dyt = Dyt(dy, N);
    std::vector<double> lap(N * N);
    for (size_t i = 0; i < lap.size(); ++i) lap[i] = dxt[i] + dyt[i];
    return lap;
}

// Ax_b: lambda * R'*(R*u) - gamma*lap + beta*u
static inline std::vector<double> Ax_b(const ProjectionOperator* R,
                                       const std::vector<double>& u,
                                       int N,
                                       double gamma,
                                       double lambda,
                                       double beta) {
    std::vector<double> Ru = R->apply(u);
    std::vector<double> RtRu = R->adjoint(Ru);
    std::vector<double> lap = laplacian(u, N);
    std::vector<double> y(N * N);
    for (int i = 0; i < N * N; ++i) {
        y[i] = lambda * RtRu[i] - gamma * lap[i] + beta * u[i];
    }
    return y;
}

// Conjugate gradient for (lambda*R'R - gamma*L + beta*I) x = rhs
static inline std::vector<double> conjgrad_b(const ProjectionOperator* R,
                                             const std::vector<double>& rhs,
                                             const std::vector<double>& u0,
                                             int N,
                                             double gamma,
                                             double lambda,
                                             double beta) {
    std::vector<double> u = u0;
    std::vector<double> Au = Ax_b(R, u, N, gamma, lambda, beta);
    std::vector<double> r(rhs.size());
    for (size_t i = 0; i < r.size(); ++i) r[i] = rhs[i] - Au[i];

    std::vector<double> p = r;
    double rsold = std::inner_product(r.begin(), r.end(), r.begin(), 0.0);
    if (rsold == 0.0) return u;

    int maxit = std::max(1, (int)std::sqrt(N)); // mirrors MATLAB approach
    const double tol = 1e-2;

    for (int it = 0; it < maxit; ++it) {
        std::vector<double> Ap = Ax_b(R, p, N, gamma, lambda, beta);
        double denom = std::inner_product(p.begin(), p.end(), Ap.begin(), 0.0);
        if (std::fabs(denom) < std::numeric_limits<double>::epsilon()) break;
        double alpha = rsold / denom;
        for (size_t i = 0; i < u.size(); ++i) u[i] += alpha * p[i];
        for (size_t i = 0; i < r.size(); ++i) r[i] -= alpha * Ap[i];
        double rsnew = std::inner_product(r.begin(), r.end(), r.begin(), 0.0);
        if (std::sqrt(rsnew) < tol) break;
        double beta_cg = rsnew / rsold;
        for (size_t i = 0; i < p.size(); ++i) p[i] = r[i] + beta_cg * p[i];
        rsold = rsnew;
    }
    return u;
}

// ---------- Main L1/L2 ADMM (returns only reconstruction) ----------
std::vector<double> L1L2_ADMM(
    const ProjectionOperator& A,
    const std::vector<double>& projections,
    int N,
    // algorithmic parameters:
    int max_outer_iters = 100,
    int max_inner_iters = 10,
    double lambda = 1.0,
    double rho1 = 1.0,
    double rho2 = 1.0,
    double beta = 1e-3,
    double inner_tol = 1e-4,
    double outer_tol = 1e-4,
    double lower_bound = 0.0,
    double upper_bound = 1.0,
    const std::vector<double>& initial = {}
) {
    double gamma = rho1 + rho2;
    std::vector<double> u;
    if (!initial.empty()) u = initial;
    else u.assign(N * N, 0.0);

    std::vector<double> e(N * N, 0.0);
    std::vector<double> dx(N * N, 0.0), dy(N * N, 0.0);
    std::vector<double> bx(N * N, 0.0), by(N * N, 0.0);
    std::vector<double> hx(N * N, 0.0), hy(N * N, 0.0);
    std::vector<double> cx(N * N, 0.0), cy(N * N, 0.0);

    for (int outer = 0; outer < max_outer_iters; ++outer) {
        std::vector<double> prev_u = u;

        // inner subproblem solved by CG loop
        std::vector<double> v = u;
        for (int inner = 0; inner < max_inner_iters; ++inner) {
            std::vector<double> prev_subu = u;

            // build rhs:
            std::vector<double> rhs(N * N, 0.0);

            // lambda * A' * projections
            std::vector<double> Atb = A.adjoint(projections);
            for (int k = 0; k < N * N; ++k) rhs[k] += lambda * Atb[k];

            // rho1 * Dxt(dx - bx)
            std::vector<double> tmp(N * N);
            for (int k = 0; k < N * N; ++k) tmp[k] = dx[k] - bx[k];
            std::vector<double> t = Dxt(tmp, N);
            for (int k = 0; k < N * N; ++k) rhs[k] += rho1 * t[k];

            // rho1 * Dyt(dy - by)
            for (int k = 0; k < N * N; ++k) tmp[k] = dy[k] - by[k];
            t = Dyt(tmp, N);
            for (int k = 0; k < N * N; ++k) rhs[k] += rho1 * t[k];

            // rho2 * Dxt(hx - cx)
            for (int k = 0; k < N * N; ++k) tmp[k] = hx[k] - cx[k];
            t = Dxt(tmp, N);
            for (int k = 0; k < N * N; ++k) rhs[k] += rho2 * t[k];

            // rho2 * Dyt(hy - cy)
            for (int k = 0; k < N * N; ++k) tmp[k] = hy[k] - cy[k];
            t = Dyt(tmp, N);
            for (int k = 0; k < N * N; ++k) rhs[k] += rho2 * t[k];

            // beta * (v - e)
            for (int k = 0; k < N * N; ++k) rhs[k] += beta * (v[k] - e[k]);

            // solve linear subproblem with CG
            u = conjgrad_b(&A, rhs, u, N, gamma, lambda, beta);

            // compute gradients of u
            std::vector<double> Dxu = Dx(u, N);
            std::vector<double> Dyu = Dy(u, N);

            // compute hnorm for shrink lambda
            double hnorm_sq = norm2sq(hx) + norm2sq(hy);
            double hnorm = std::sqrt(hnorm_sq);
            double shrink_lambda = (hnorm == 0.0) ? 1e12 : (1.0 / (rho1 * hnorm));

            // dx = shrink(Dxu + bx, shrink_lambda)
            std::vector<double> buf(N * N);
            for (int k = 0; k < N * N; ++k) buf[k] = Dxu[k] + bx[k];
            shrink_inplace(dx, buf, shrink_lambda);

            // dy = shrink(Dyu + by, shrink_lambda)
            for (int k = 0; k < N * N; ++k) buf[k] = Dyu[k] + by[k];
            shrink_inplace(dy, buf, shrink_lambda);

            // update bx, by
            for (int k = 0; k < N * N; ++k) {
                bx[k] += (Dxu[k] - dx[k]);
                by[k] += (Dyu[k] - dy[k]);
            }

            // update v (box constraints)
            v = u;
            for (int k = 0; k < N * N; ++k) {
                double vv = u[k] + e[k];
                if (vv < lower_bound) vv = lower_bound;
                if (vv > upper_bound) vv = upper_bound;
                v[k] = vv;
            }

            // update e
            for (int k = 0; k < N * N; ++k) e[k] += u[k] - v[k];

            // inner stopping
            double num = 0.0, den = 0.0;
            for (int k = 0; k < N * N; ++k) {
                double d = prev_subu[k] - u[k];
                num += d * d;
                den += u[k] * u[k];
            }
            double subu_stepsize = (den == 0.0) ? std::sqrt(num) : std::sqrt(num) / std::sqrt(den);
            if (subu_stepsize < inner_tol) break;
        } // end inner loop

        // update h
        std::vector<double> Dxu = Dx(u, N);
        std::vector<double> Dyu = Dy(u, N);
        std::vector<double> d1(N * N), d2(N * N);
        for (int k = 0; k < N * N; ++k) { d1[k] = Dxu[k] + cx[k]; d2[k] = Dyu[k] + cy[k]; }
        double etha_sq = norm2sq(d1) + norm2sq(d2);
        double etha = std::sqrt(etha_sq);
        double cval = norm1(dx) + norm1(dy);

        if (etha == 0.0) {
            double factor = std::pow(cval / rho2, 1.0 / 3.0) / std::sqrt((double)(N * N) * 2.0);
            for (int k = 0; k < N * N; ++k) { hx[k] = factor; hy[k] = factor; }
        } else {
            double a = 27.0 * cval / (rho2 * (etha * etha * etha)) + 2.0;
            double tmp_in = a * a - 4.0;
            if (tmp_in < 0.0) tmp_in = 0.0;
            double C = std::pow((a + std::sqrt(tmp_in)) / 2.0, 1.0 / 3.0);
            if (C == 0.0) C = 1e-12;
            double tau = (1.0 + C + 1.0 / C) / 3.0;
            for (int k = 0; k < N * N; ++k) { hx[k] = tau * d1[k]; hy[k] = tau * d2[k]; }
        }

        // update cx, cy
        for (int k = 0; k < N * N; ++k) {
            cx[k] += Dxu[k] - hx[k];
            cy[k] += Dyu[k] - hy[k];
        }

        // outer stopping
        double diffsq = 0.0;
        for (int k = 0; k < N * N; ++k) {
            double d = u[k] - prev_u[k];
            diffsq += d * d;
        }
        double step = std::sqrt(diffsq) / std::sqrt((double)(N * N));
        if (step < outer_tol) break;
    } // end outer loop

    return u; // final reconstruction
}

// ---------- IdentityProjection for quick testing ----------
struct IdentityProjection : public ProjectionOperator {
    std::vector<double> apply(const std::vector<double>& x) const override { return x; }
    std::vector<double> adjoint(const std::vector<double>& y) const override { return y; }
};

// ---------- optional test main ----------
#ifdef L1L2_ADMM_TEST_MAIN
int main() {
    int N = 64;
    IdentityProjection R;
    // create a simple phantom
    std::vector<double> img(N * N, 0.0);
    for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c) {
        double rr = r - N/2.0, cc = c - N/2.0;
        if (rr*rr + cc*cc < (N/4.0)*(N/4.0)) img[idx(r,c,N)] = 1.0;
    }
    // projections (identity)
    std::vector<double> projections = img;

    // call solver
    std::vector<double> initial(N * N, 0.5);
    std::vector<double> recon = L1L2_ADMM(R, projections, N,
                                          50, 5, // outer, inner iters
                                          1.0,   // lambda
                                          1.0,   // rho1
                                          1.0,   // rho2
                                          1e-3,  // beta
                                          1e-4,  // inner_tol
                                          1e-4,  // outer_tol
                                          0.0,   // lower bound
                                          1.0,   // upper bound
                                          initial);

    std::cout << "Recon[0..9]: ";
    for (int i = 0; i < 10; ++i) std::cout << recon[i] << " ";
    std::cout << "\n";
    return 0;
}
#endif
