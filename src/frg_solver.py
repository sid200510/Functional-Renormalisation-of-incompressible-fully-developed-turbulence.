import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from mpi4py import MPI


T, L = 0, 1

class FRGGrid:
    def __init__(self, p_grid, omega_grid, f_nu_current, f_d_current, f_nu_next, f_d_next, tail_points=200, fallback_alpha_p=2.0, fallback_alpha_w=1.0):
        self.p_grid = np.asarray(p_grid, dtype=np.float64)
        self.omega_grid = np.asarray(omega_grid, dtype=np.float64)
        if self.p_grid.ndim != 1 or self.omega_grid.ndim != 1:
            raise ValueError("p_grid and omega_grid must be one-dimensional.")
        if not np.all(np.diff(self.p_grid) > 0.0):
            raise ValueError("p_grid must be strictly increasing.")
        if not np.all(np.diff(self.omega_grid) > 0.0):
            raise ValueError("omega_grid must be strictly increasing.")

        self.expected_shape = (2, self.p_grid.size, self.omega_grid.size)
        self.f_nu_current = np.asarray(f_nu_current, dtype=np.float64)
        self.f_d_current = np.asarray(f_d_current, dtype=np.float64)
        self.f_nu_next = np.asarray(f_nu_next, dtype=np.float64)
        self.f_d_next = np.asarray(f_d_next, dtype=np.float64)

        if self.f_nu_current.shape != self.expected_shape:
            raise ValueError(f"f_nu_current must have shape {self.expected_shape}, received {self.f_nu_current.shape}.")
        if self.f_d_current.shape != self.expected_shape:
            raise ValueError(f"f_d_current must have shape {self.expected_shape}, received {self.f_d_current.shape}.")
        if self.f_nu_next.shape != self.expected_shape:
            raise ValueError(f"f_nu_next must have shape {self.expected_shape}, received {self.f_nu_next.shape}.")
        if self.f_d_next.shape != self.expected_shape:
            raise ValueError(f"f_d_next must have shape {self.expected_shape}, received {self.f_d_next.shape}.")

        self.tail_points = int(tail_points)
        self.fallback_alpha_p = float(fallback_alpha_p)    # need to check if the fall back alphas are being used in the code
        self.fallback_alpha_w = float(fallback_alpha_w)
        self._refresh_current_state()

    def _refresh_current_state(self):
        self.f_nu_T_grid = self.f_nu_current[T]
        self.f_nu_L_grid = self.f_nu_current[L]
        self.f_d_T_grid = self.f_d_current[T]
        self.f_d_L_grid = self.f_d_current[L]

        self.alpha_p_nu_T, self.alpha_w_nu_T = self._fit_power_law_exponents(self.f_nu_T_grid)
        self.alpha_p_nu_L, self.alpha_w_nu_L = self._fit_power_law_exponents(self.f_nu_L_grid)
        self.alpha_p_d_T, self.alpha_w_d_T = self._fit_power_law_exponents(self.f_d_T_grid)
        self.alpha_p_d_L, self.alpha_w_d_L = self._fit_power_law_exponents(self.f_d_L_grid)

        self.f_nu_T_interp = self._make_interpolator(self.f_nu_T_grid)
        self.f_nu_L_interp = self._make_interpolator(self.f_nu_L_grid)
        self.f_d_T_interp = self._make_interpolator(self.f_d_T_grid)
        self.f_d_L_interp = self._make_interpolator(self.f_d_L_grid)

    def swap_buffers(self):
        self.f_nu_current, self.f_nu_next = self.f_nu_next, self.f_nu_current
        self.f_d_current, self.f_d_next = self.f_d_next, self.f_d_current
        self._refresh_current_state()

    def _make_interpolator(self, values):
        return RegularGridInterpolator((self.p_grid, self.omega_grid), values, method="linear", bounds_error=False, fill_value=None)

    def _fit_power_law_exponents(self, values):
        n_p = min(self.tail_points, self.p_grid.size)
        n_w = min(self.tail_points, self.omega_grid.size)
        p_tail = self.p_grid[-n_p:]
        omega_tail = self.omega_grid[-n_w:]
        f_tail = values[-n_p:, -n_w:]
        P, W = np.meshgrid(p_tail, omega_tail, indexing="ij")
        abs_f = np.abs(f_tail)
        abs_w = np.abs(W)
        eps = 1e-14
        mask = np.isfinite(abs_f) & np.isfinite(P) & np.isfinite(abs_w) & (abs_f > eps) & (P > eps) & (abs_w > eps)
        number_valid = int(np.count_nonzero(mask))
        if number_valid < 10:
            return self.fallback_alpha_p, self.fallback_alpha_w

        y = np.log(abs_f[mask])
        log_p = np.log(P[mask])
        log_w = np.log(abs_w[mask])
        design_matrix = np.column_stack((np.ones_like(y), -log_p, -log_w))
        coefficients, _, _, _ = np.linalg.lstsq(design_matrix, y, rcond=None)
        alpha_p = float(np.clip(coefficients[1], -10.0, 10.0))
        alpha_w = float(np.clip(coefficients[2], -10.0, 10.0))
        return alpha_p, alpha_w

    def _eval_power_law(self, interpolator, p, omega, alpha_p, alpha_w):
        p, omega = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(omega, dtype=np.float64))
        scalar_output = p.ndim == 0
        output_shape = p.shape
        p_flat = p.ravel()
        omega_flat = omega.ravel()

        if np.any(p_flat < 0.0):
            raise ValueError("Momentum magnitudes cannot be negative.")

        p_clip = np.clip(p_flat, self.p_grid[0], self.p_grid[-1])
        omega_clip = np.clip(omega_flat, self.omega_grid[0], self.omega_grid[-1])
        interpolation_points = np.column_stack((p_clip, omega_clip))
        boundary_values = interpolator(interpolation_points)

        eps = 1e-14
        high_p = p_flat > self.p_grid[-1]
        p_ratio = np.where(high_p, p_flat / np.maximum(np.abs(p_clip), eps), 1.0)
        momentum_factor = p_ratio**(-alpha_p)

        outside_omega = (omega_flat < self.omega_grid[0]) | (omega_flat > self.omega_grid[-1])
        omega_ratio = np.where(outside_omega, np.abs(omega_flat) / np.maximum(np.abs(omega_clip), eps), 1.0)
        frequency_factor = omega_ratio**(-alpha_w)

        result = (boundary_values * momentum_factor * frequency_factor).reshape(output_shape)
        if scalar_output:
            return result.reshape(())
        return result

    def f_nu_T(self, p, omega):
        return self._eval_power_law(self.f_nu_T_interp, p, omega, self.alpha_p_nu_T, self.alpha_w_nu_T)

    def f_nu_L(self, p, omega):
        return self._eval_power_law(self.f_nu_L_interp, p, omega, self.alpha_p_nu_L, self.alpha_w_nu_L)

    def f_d_T(self, p, omega):
        return self._eval_power_law(self.f_d_T_interp, p, omega, self.alpha_p_d_T, self.alpha_w_d_T)

    def f_d_L(self, p, omega):
        return self._eval_power_law(self.f_d_L_interp, p, omega, self.alpha_p_d_L, self.alpha_w_d_L)

class FlowParameters:
    def __init__(self, nu0=1.0, D0=1.0, k0=1.0, eta_nu=4/3, eta_D=3.0, a=3.5):
        self.nu0 = float(nu0)
        self.D0 = float(D0)
        self.k0 = float(k0)
        self.eta_nu = float(eta_nu)
        self.eta_D = float(eta_D)
        self.a = float(a)

    def nu_k(self, k):
        return self.nu0 * (float(k) / self.k0)**(-self.eta_nu)

    def D_k(self, k):
        return self.D0 * (float(k) / self.k0)**(-self.eta_D)

    def R_scalar(self, p, k, eps=1e-14):
        p = np.asarray(p, dtype=np.float64)
        p2 = np.sum(p * p, axis=-1)
        k = float(k)
        x = p2 / k**2
        den = np.expm1(x)
        safe = np.where(np.abs(den) > eps, den, 1.0)
        nu = self.nu_k(k)
        return np.where(p2 < eps, nu * self.a * k**2, nu * p2 * self.a / safe)

    def Nkappa_scalar(self, p, k):
        p = np.asarray(p, dtype=np.float64)
        p2 = np.sum(p * p, axis=-1)
        k = float(k)
        x = p2 / k**2
        return self.D_k(k) * x * np.exp(-x)

    def dRds_scalar(self, p, k, eps=1e-14):
        p = np.asarray(p, dtype=np.float64)
        p2 = np.sum(p * p, axis=-1)
        k = float(k)
        x = p2 / k**2
        em = np.exp(-x)
        den = -np.expm1(-x)
        safe = np.where(np.abs(den) > eps, den, 1.0)
        r = self.a * em / safe
        rp = -self.a * em / safe**2
        nu = self.nu_k(k)
        return np.where(p2 < eps, (2.0 - self.eta_nu) * nu * self.a * k**2, nu * p2 * (-self.eta_nu * r - 2.0 * x * rp))

    def dNkappads_scalar(self, p, k):
        p = np.asarray(p, dtype=np.float64)
        p2 = np.sum(p * p, axis=-1)
        k = float(k)
        x = p2 / k**2
        N = self.D_k(k) * x * np.exp(-x)
        return N * (-self.eta_D - 2.0 + 2.0 * x)

    def dNkappadk_scalar(self, p, k):
        return self.dNkappads_scalar(p, k) / float(k)

####the eps below is low to not have divergences######
class VerticesAndCoefficients:
    def __init__(self, grid, flow, eps=1e-3, validate=True):
        self.grid = grid
        self.flow = flow
        self.eps = float(eps)
        self.validate = bool(validate)

    # ------------------------------------------------------------------
    # basic helpers
    # ------------------------------------------------------------------
    def _check_scalar(self, p, w):
        p = np.asarray(p)
        w = np.asarray(w)
        return p.ndim == 1 and w.ndim == 0

    @staticmethod
    def _restore_scalar_output(value, scalar_output):
        value = np.asarray(value)
        return value.reshape(()) if scalar_output else value

    def _validate_nonzero(self, values, eps, message):
        if self.validate and np.any(np.abs(values) < eps):
            bad_indices = np.flatnonzero(np.abs(values) < eps).tolist()
            raise ZeroDivisionError(f"{message} Invalid batch indices: {bad_indices}")

    def _safe_denominator(self, denominator):
        """Clamp |denominator| to >= eps, keeping the sign."""
        denominator = np.asarray(denominator, dtype=np.float64)
        sign = np.where(denominator < 0.0, -1.0, 1.0)
        count = int(np.sum(np.abs(denominator) < self.eps))
        if count > 0:
            print(f"Number of denominator values < eps: {count}",flush=True)
            print(np.min(np.abs(denominator)),flush=True)
            print(np.max(np.abs(denominator)),flush=True)
        return np.where(np.abs(denominator) >= self.eps, denominator, sign * self.eps)

    def _safe_divide(self, numerator, denominator):
        """Divide, using a denominator of 1e-4 where |denominator| < 1e-4."""
        numerator = np.asarray(numerator, dtype=np.float64)
        denominator = np.asarray(denominator, dtype=np.float64)
        small = np.abs(denominator) < 1e-4
        safe_den = np.where(small, 1e-4, denominator)
        return numerator / safe_den

    def _P(self, k):
        """Returns (transverse, longitudinal) projectors."""
        k = np.asarray(k, dtype=np.float64)
        k2 = np.sum(k * k, axis=-1)
        safe = np.where(k2 >= self.eps, k2, 1.0)
        I = np.eye(k.shape[-1], dtype=np.float64)
        proj = k[..., :, None] * k[..., None, :] / safe[..., None, None]
        Pt = I - proj
        Pl = np.where((k2 >= self.eps)[..., None, None], proj, 0.0)
        return Pt, Pl

    @staticmethod
    def _mix(Pt, Pl, X):
        """sum_r P^r X_r = P^perp X_T + P^parallel X_L, with X stacked as [T, L]."""
        return Pt * X[T] + Pl * X[L]

    # ------------------------------------------------------------------
    # propagators
    # ------------------------------------------------------------------
    def G_uu_and_uubar(self, p, omega, k_rg, eps=1e-14):
        """FRG-1 transverse propagators using f_T^nu and f_T^D."""
        scalar_output = self._check_scalar(p, omega)
        p = np.asarray(p, dtype=np.float64)
        w = np.asarray(omega, dtype=np.float64)

        if p.ndim < 1:
            raise ValueError("p must have shape (d,) or (..., d).")

        p2 = np.sum(p * p, axis=-1)
        self._validate_nonzero(p2, eps, "The transverse propagator is undefined at |p|=0.")
        pm = np.sqrt(p2)

        fp = self.grid.f_nu_T(pm, w)
        fm = self.grid.f_nu_T(pm, -w)
        fd = self.grid.f_d_T(pm, w)

        R = self.flow.R_scalar(p, k_rg)
        N = self.flow.Nkappa_scalar(p, k_rg)

        tp = -p2 * fp + R - 1j * w
        tm = -p2 * fm + R + 1j * w
        t02 = -p2**2 * fd - 2.0 * N
        den = tp * tm

        if np.any(np.abs(den) < self.eps):
            print("denominator_uu is less than eps",flush=True)
        if np.any(np.abs(tm) < self.eps):
            print("tau11_minus is less than eps",flush=True)

        self._validate_nonzero(den, eps, "G_uu denominator is zero or numerically too small.")
        self._validate_nonzero(tm, eps, "G_uubar denominator is zero or numerically too small.")

        Guu = -(t02 / den)
        Guubar = 1.0 / tm
        return self._restore_scalar_output(Guu, scalar_output), self._restore_scalar_output(Guubar, scalar_output)

    # ------------------------------------------------------------------
    # threshold functions A
    # ------------------------------------------------------------------
    def _A_v(self, p, w1, w2, f_nu):
        p = np.asarray(p, dtype=np.float64)
        w1 = np.asarray(w1, dtype=np.float64)
        w2 = np.asarray(w2, dtype=np.float64)
        pm = np.linalg.norm(p, axis=-1)
        f12 = f_nu(pm, w1 + w2)
        f1 = f_nu(pm, w1)
        return self._safe_divide(f12 - f1, w2) / 2.0

    def _A_d(self, p, w1, w2, f_d):
        p = np.asarray(p, dtype=np.float64)
        w1 = np.asarray(w1, dtype=np.float64)
        w2 = np.asarray(w2, dtype=np.float64)
        pm = np.linalg.norm(p, axis=-1)
        f1 = -f_d(pm, w1)
        f2 = -f_d(pm, w2)
        return self._safe_divide(f1 - f2, w1 - w2) / 2.0

    def A_v_T(self, p, w1, w2):
        """A_T^v(p,w1,w2)=[f_T^nu(p,w1+w2)-f_T^nu(p,w1)]/(2w2)."""
        return self._A_v(p, w1, w2, self.grid.f_nu_T)

    def A_v_L(self, p, w1, w2):
        """A_L^v(p,w1,w2)=[f_L^nu(p,w1+w2)-f_L^nu(p,w1)]/(2w2)."""
        return self._A_v(p, w1, w2, self.grid.f_nu_L)

    def A_d_T(self, p, w1, w2):
        """A_T^d(p,w1,w2)=[-f_T^D(p,w1)+f_T^D(p,w2)]/[2(w1-w2)]."""
        return self._A_d(p, w1, w2, self.grid.f_d_T)

    def A_d_L(self, p, w1, w2):
        """A_L^d(p,w1,w2)=[-f_L^D(p,w1)+f_L^D(p,w2)]/[2(w1-w2)]."""
        return self._A_d(p, w1, w2, self.grid.f_d_L)

    # ------------------------------------------------------------------
    # threshold functions D
    # ------------------------------------------------------------------
    def _D_equal_pair_value(self, f_a, f_b, a, b):
        term = self._safe_divide(f_a, a) - self._safe_divide(f_b, b)
        return self._safe_divide(term, a - b)

    def _D(self,p,w1,w2,w3,f_eval,scale,sign,zero_small):
        scalar_output=self._check_scalar(p,w1)
        p=np.asarray(p,dtype=np.float64)
        w1=np.asarray(w1,dtype=np.float64)
        w2=np.asarray(w2,dtype=np.float64)
        w3=np.asarray(w3,dtype=np.float64)

        if scalar_output:
            p=p[None,:]
            w1=w1.reshape(1)
            w2=w2.reshape(1)
            w3=w3.reshape(1)

        pm=np.linalg.norm(p,axis=-1)
        x123=w1+w2+w3
        x12=w1+w2
        x1=w1

        e1=np.abs(x123-x12)<self.eps
        e2=np.abs(x12-x1)<self.eps
        e3=np.abs(x123-x1)<self.eps
        all_equal=e1&e2
        m1=e1&~all_equal
        m2=e2&~all_equal
        m3=e3&~all_equal
        mg=~(m1|m2|m3)

        out=np.empty(x123.size,dtype=np.float64)

        def f(pp,ww):
            return sign*f_eval(pp,ww)

        if np.any(m1):
            a,b=x123[m1],x1[m1]
            out[m1]=self._D_equal_pair_value(f(pm[m1],a),f(pm[m1],b),a,b)

        if np.any(m2):
            a,b=x12[m2],x123[m2]
            out[m2]=self._D_equal_pair_value(f(pm[m2],a),f(pm[m2],b),a,b)

        if np.any(m3):
            a,b=x123[m3],x12[m3]
            out[m3]=self._D_equal_pair_value(f(pm[m3],a),f(pm[m3],b),a,b)

        if np.any(mg):
            a=w1[mg]
            b=w2[mg]
            c=w3[mg]

            f123=f(pm[mg],a+b+c)
            f12=f(pm[mg],a+b)
            f1=f(pm[mg],a)

            numerator=b*f123-(b+c)*f12+c*f1
            denominator=self._safe_denominator(b*c*(b+c))

            out[mg]=numerator/denominator

        out=out/scale

        if zero_small:
            out=np.where(np.abs(out)<1e-12,0.0,out)

        return out[0].reshape(()) if scalar_output else out

    def D_v_T(self, p, w1, w2, w3):
        """D_T^v evaluated using f_T^nu."""
        return self._D(p, w1, w2, w3, self.grid.f_nu_T, 3.0, 1.0, True)

    def D_v_L(self, p, w1, w2, w3):
        """D_L^v evaluated using f_L^nu."""
        return self._D(p, w1, w2, w3, self.grid.f_nu_L, 3.0, 1.0, True)

    def D_d_T(self, p, w1, w2, w3):
        """D_T^d evaluated using -f_T^D."""
        return self._D(p, w1, w2, w3, self.grid.f_d_T, 4.0, -1.0, False)

    def D_d_L(self, p, w1, w2, w3):
        """D_L^d evaluated using -f_L^D."""
        return self._D(p, w1, w2, w3, self.grid.f_d_L, 4.0, -1.0, False)

    # ------------------------------------------------------------------
    # stacked [T, L] helpers
    # ------------------------------------------------------------------
    def _Av_TL(self, p, w1, w2):
        return np.stack((self.A_v_T(p, w1, w2), self.A_v_L(p, w1, w2)), axis=0)

    def _Ad_TL(self, p, w1, w2):
        return np.stack((self.A_d_T(p, w1, w2), self.A_d_L(p, w1, w2)), axis=0)

    def _Dv_TL(self, p, w1, w2, w3):
        return np.stack((self.D_v_T(p, w1, w2, w3), self.D_v_L(p, w1, w2, w3)), axis=0)

    def _Dd_TL(self, p, w1, w2, w3):
        return np.stack((self.D_d_T(p, w1, w2, w3), self.D_d_L(p, w1, w2, w3)), axis=0)

    # ------------------------------------------------------------------
    # nu four-point: FRG-8T/L, FRG-9T/L
    # ------------------------------------------------------------------
    def coefficients_nu_four_point(self, p, q, w1, w2):
        """Returns c1, c2 with shape (2, B)."""
        p = np.asarray(p, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        w1 = np.asarray(w1, dtype=np.float64)
        w2 = np.asarray(w2, dtype=np.float64)
        B, d = q.shape
        p2 = np.einsum("bi,bi->b", p, p)
        q2 = np.einsum("bi,bi->b", q, q)
        pq = p + q
        pmq = p - q
        qmp = q - p
        Pp, Lp = self._P(p)
        Pq, Lq = self._P(q)

        Dv1 = self._Dv_TL(-q, w1, w2, -w2)
        Dv2 = self._Dv_TL(q, w1, -w2, w2)
        Dv3 = self._Dv_TL(q, -w2, w1, w2)
        Dv4 = self._Dv_TL(-q, w2, w1, -w2)
        Dd1 = self._Dd_TL(-q, w2, w1, -w2)
        Dd2 = self._Dd_TL(-p, w1, w2, -w1)

        c1 = np.zeros((2, B), dtype=np.complex128)
        c2 = np.zeros((2, B), dtype=np.complex128)

        for i in range(d):
            for j in range(d):
                for b in range(d):
                    for c in range(d):
                        Pbc_q = Pq[:, b, c]
                        for dd in range(d):
                            Pdb_q = Pq[:, dd, b]
                            brace_c1 = (
                                p[:, c] * pq[:, dd] * self._mix(Pp[:, i, j], Lp[:, i, j], Dv1)
                                + p[:, dd] * pmq[:, c] * self._mix(Pp[:, i, j], Lp[:, i, j], Dv2)
                                - q[:, i] * pmq[:, c] * self._mix(Pp[:, j, dd], Lp[:, j, dd], Dv3)
                                + q[:, i] * pq[:, dd] * self._mix(Pp[:, c, j], Lp[:, c, j], Dv4)
                            )
                            brace_c2 = (
                                -q[:, i] * pmq[:, c] * p2 * self._mix(Pp[:, dd, j], Lp[:, dd, j], Dd1)
                                - p[:, c] * qmp[:, i] * q2 * self._mix(Pq[:, dd, j], Lq[:, dd, j], Dd2)
                            )
                            common = Pbc_q * Pdb_q
                            c1[T] += p2 * Pp[:, i, j] * common * brace_c1
                            c1[L] += p2 * Lp[:, i, j] * common * brace_c1
                            c2[T] += Pp[:, i, j] * common * brace_c2
                            c2[L] += Lp[:, i, j] * common * brace_c2

        return c1, c2

    # ------------------------------------------------------------------
    # nu three-point: FRG-10 .. FRG-14
    # ------------------------------------------------------------------
    def coefficients_nu_three_point(self, p, q, w1, w2):
        """Returns c1, c2, c3, c4 with shape (2, B)."""
        p = np.asarray(p, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        w1 = np.asarray(w1, dtype=np.float64)
        w2 = np.asarray(w2, dtype=np.float64)
        B, d = q.shape
        p2 = np.einsum("bi,bi->b", p, p)
        q2 = np.einsum("bi,bi->b", q, q)
        pq = p + q
        pq2 = np.einsum("bi,bi->b", pq, pq)
        Pp, Lp = self._P(p)
        Pq, Lq = self._P(q)
        Ppq, Lpq = self._P(pq)
        delta = np.eye(d, dtype=np.float64)

        Av_p_b1 = self._Av_TL(p, w1, w2)
        Av_q_b1 = self._Av_TL(q, w2, w1)
        Av_pq_b2 = self._Av_TL(pq, w1 + w2, -w2)
        Av_q_b2 = self._Av_TL(q, -w2, w1 + w2)
        Av_p_b3 = self._Av_TL(p, w1, -(w2 + w1))
        Av_pq_b3 = self._Av_TL(pq, -(w2 + w1), w1)

        Ad_q_c2 = self._Ad_TL(q, w1, -w2)
        Ad_p_c2 = self._Ad_TL(p, -w1, w2)
        Ad_q_c3 = self._Ad_TL(q, w2, w1 + w2)
        Ad_pq_c3 = self._Ad_TL(pq, -w2, -(w1 + w2))

        b1 = np.zeros((2, B, d, d, d), dtype=np.complex128)
        b2 = np.zeros((B, d, d, d), dtype=np.complex128)
        b3 = np.zeros((2, B, d, d, d), dtype=np.complex128)
        c2_right = np.zeros((B, d, d, d), dtype=np.complex128)
        c3_left = np.zeros((2, B, d, d, d), dtype=np.complex128)

        for i in range(d):
            for j in range(d):
                for b in range(d):
                    for c in range(d):
                        Pbc_q = Pq[:, b, c]
                        for dd in range(d):
                            b1_core = (
                                -1j * (q[:, i] * delta[c, dd] + p[:, c] * delta[i, dd])
                                - pq2 * (-p[:, c] * self._mix(Ppq[:, i, dd], Lpq[:, i, dd], Av_p_b1)
                                         - q[:, i] * self._mix(Ppq[:, c, dd], Lpq[:, c, dd], Av_q_b1))
                            )
                            b1[T, :, j, b, dd] += Pp[:, i, j] * Pbc_q * b1_core
                            b1[L, :, j, b, dd] += Lp[:, i, j] * Pbc_q * b1_core

                            b3_core = (
                                -1j * (-pq[:, i] * delta[c, dd] + p[:, dd] * delta[i, c])
                                - q2 * (-p[:, dd] * self._mix(Pq[:, i, c], Lq[:, i, c], Av_p_b3)
                                        + pq[:, i] * self._mix(Pq[:, c, dd], Lq[:, c, dd], Av_pq_b3))
                            )
                            # free index is dd (c is contracted); Code 2 stored this at [.., c]
                            b3[T, :, j, b, dd] += Pp[:, i, j] * Ppq[:, b, c] * b3_core
                            b3[L, :, j, b, dd] += Lp[:, i, j] * Ppq[:, b, c] * b3_core

                            c3_core = (
                                -q[:, i] * pq2 * self._mix(Ppq[:, c, dd], Lpq[:, c, dd], Ad_q_c3)
                                + pq[:, i] * q2 * self._mix(Pq[:, c, dd], Lq[:, c, dd], Ad_pq_c3)
                            )
                            c3_left[T, :, j, b, dd] += Pp[:, i, j] * Pbc_q * c3_core
                            c3_left[L, :, j, b, dd] += Lp[:, i, j] * Pbc_q * c3_core

        for j in range(d):
            for b in range(d):
                for dd in range(d):
                    for e in range(d):
                        Pde_pq = Ppq[:, dd, e]
                        for f in range(d):
                            Pfb_q = Pq[:, f, b]
                            b2_core = (
                                -1j * (-q[:, e] * delta[f, j] + pq[:, f] * delta[e, j])
                                - p2 * (-pq[:, f] * self._mix(Pp[:, e, j], Lp[:, e, j], Av_pq_b2)
                                        + q[:, e] * self._mix(Pp[:, f, j], Lp[:, f, j], Av_q_b2))
                            )
                            b2[:, j, b, dd] += Pde_pq * b2_core * Pfb_q
                            c2_core = (
                                q[:, e] * p2 * self._mix(Pp[:, j, f], Lp[:, j, f], Ad_q_c2)
                                + p[:, e] * q2 * self._mix(Pq[:, j, f], Lq[:, j, f], Ad_p_c2)
                            )
                            c2_right[:, j, b, dd] += Pde_pq * c2_core * Pfb_q

        c1 = np.sum(b1 * b2[None, ...], axis=(2, 3, 4))
        c2 = np.sum(b1 * c2_right[None, ...], axis=(2, 3, 4))
        c3 = np.sum(c3_left * b2[None, ...], axis=(2, 3, 4))
        c4 = np.sum(b3 * b2[None, ...], axis=(2, 3, 4))
        return c1, c2, c3, c4

    # ------------------------------------------------------------------
    # noise four-point (Sec. 5.3.2)
    # ------------------------------------------------------------------
    def coefficient_d_four_point(self, p, q, w1, w2):
        """Returns coefficient with shape (2, B)."""
        p = np.asarray(p, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        w1 = np.asarray(w1, dtype=np.float64)
        w2 = np.asarray(w2, dtype=np.float64)
        B, d = q.shape
        p2 = np.einsum("bi,bi->b", p, p)
        pq = p + q
        pmq = p - q
        qmp = q - p
        Pp, Lp = self._P(p)
        Pq, Lq = self._P(q)

        D1 = self._Dd_TL(p, w2, -w2, w1)
        D2 = self._Dd_TL(p, -w2, w2, w1)
        D3 = self._Dd_TL(p, w2, -w2, -w1)
        D4 = self._Dd_TL(p, -w2, w2, -w1)

        coefficient = np.zeros((2, B), dtype=np.complex128)

        for i in range(d):
            for j in range(d):
                for a in range(d):
                    for c in range(d):
                        Pac_q = Pq[:, a, c]
                        for dd in range(d):
                            brace = (
                                p[:, dd] * pmq[:, c] * self._mix(Pp[:, i, j], Lp[:, i, j], D1)
                                + p[:, c] * pq[:, dd] * self._mix(Pp[:, i, j], Lp[:, i, j], D2)
                                + p[:, dd] * pq[:, c] * self._mix(Pp[:, i, j], Lp[:, i, j], D3)
                                - p[:, c] * qmp[:, dd] * self._mix(Pp[:, i, j], Lp[:, i, j], D4)
                            )
                            common = Pac_q * p2 * Pq[:, dd, a]
                            coefficient[T] += Pp[:, i, j] * common * brace
                            coefficient[L] += Lp[:, i, j] * common * brace

        return coefficient

    # ------------------------------------------------------------------
    # noise three-point (0,2): c1..c6
    # ------------------------------------------------------------------
    def products_d_three_point(self,p,q,w1,w2):
        p=np.asarray(p,dtype=np.float64)
        q=np.asarray(q,dtype=np.float64)
        w1=np.asarray(w1,dtype=np.float64)
        w2=np.asarray(w2,dtype=np.float64)
        batch_size,d_space=q.shape
        p2=np.einsum("bi,bi->b",p,p)
        q2=np.einsum("bi,bi->b",q,q)
        p_plus_q=p+q
        pq2=np.einsum("bi,bi->b",p_plus_q,p_plus_q)
        P_p,L_p=self._P(p)
        P_q,L_q=self._P(q)
        P_pq,L_pq=self._P(p_plus_q)
        delta=np.eye(d_space,dtype=np.float64)

        Av_q_a1=self._Av_TL(q,w2,-(w1+w2))
        Av_pq_a1=self._Av_TL(p_plus_q,-(w1+w2),w2)
        Av_pq_a2=self._Av_TL(p_plus_q,w1+w2,-w2)
        Av_q_a2=self._Av_TL(q,-w2,w1+w2)

        Ad_q_a3=self._Ad_TL(q,w1,-w2)
        Ad_p_a3=self._Ad_TL(p,-w1,w2)
        Ad_p_a4=self._Ad_TL(p,w1,-w2)
        Ad_q_a4=self._Ad_TL(q,-w1,w2)
        Ad_pq_a5=self._Ad_TL(p_plus_q,w1+w2,w1)
        Ad_p_a5=self._Ad_TL(p,-w1,-(w1+w2))
        Ad_p_a6=self._Ad_TL(p,w1,w1+w2)
        Ad_pq_a6=self._Ad_TL(p_plus_q,-(w1+w2),w1)

        a1=np.zeros((2,batch_size,d_space,d_space,d_space),dtype=np.complex128)
        a2=np.zeros((batch_size,d_space,d_space,d_space),dtype=np.complex128)
        a3=np.zeros((batch_size,d_space,d_space,d_space),dtype=np.complex128)
        a4=np.zeros((2,batch_size,d_space,d_space,d_space),dtype=np.complex128)
        a5=np.zeros((batch_size,d_space,d_space,d_space),dtype=np.complex128)
        a6=np.zeros((2,batch_size,d_space,d_space,d_space),dtype=np.complex128)

        for i in range(d_space):
            for j in range(d_space):
                for a in range(d_space):
                    for c in range(d_space):
                        Pac_q=P_q[:,a,c]
                        for d_idx in range(d_space):
                            a1_core=-1j*(-p[:,c]*delta[d_idx,i]+q[:,d_idx]*delta[c,i])-p2*(-q[:,d_idx]*self._mix(P_p[:,c,i],L_p[:,c,i],Av_q_a1)+p[:,c]*self._mix(P_p[:,d_idx,i],L_p[:,d_idx,i],Av_pq_a1))
                            a4_core=-p[:,d_idx]*q2*self._mix(P_q[:,i,c],L_q[:,i,c],Ad_p_a4)-q[:,d_idx]*p2*self._mix(P_p[:,i,c],L_p[:,i,c],Ad_q_a4)
                            a6_core=-p[:,c]*pq2*self._mix(P_pq[:,i,d_idx],L_pq[:,i,d_idx],Ad_p_a6)+p_plus_q[:,c]*p2*self._mix(P_p[:,i,d_idx],L_p[:,i,d_idx],Ad_pq_a6)
                            for e in range(d_space):
                                Pde_pq=P_pq[:,d_idx,e]
                                a1[T,:,a,j,e]+=Pac_q*P_p[:,i,j]*a1_core*Pde_pq
                                a1[L,:,a,j,e]+=Pac_q*L_p[:,i,j]*a1_core*Pde_pq
                                a4[T,:,a,j,e]+=Pac_q*P_p[:,i,j]*a4_core*Pde_pq
                                a4[L,:,a,j,e]+=Pac_q*L_p[:,i,j]*a4_core*Pde_pq
                                a6[T,:,a,j,e]+=P_pq[:,a,c]*P_p[:,i,j]*a6_core*P_q[:,d_idx,e]
                                a6[L,:,a,j,e]+=P_pq[:,a,c]*L_p[:,i,j]*a6_core*P_q[:,d_idx,e]

        for a in range(d_space):
            for j in range(d_space):
                for e in range(d_space):
                    for f in range(d_space):
                        Pfa_q=P_q[:,f,a]
                        a2_core=-1j*(p_plus_q[:,f]*delta[e,j]-q[:,e]*delta[f,j])-p2*(-p_plus_q[:,f]*self._mix(P_p[:,e,j],L_p[:,e,j],Av_pq_a2)+q[:,e]*self._mix(P_p[:,f,j],L_p[:,f,j],Av_q_a2))
                        a3_core=q[:,e]*p2*self._mix(P_p[:,j,f],L_p[:,j,f],Ad_q_a3)+p[:,e]*q2*self._mix(P_q[:,j,f],L_q[:,j,f],Ad_p_a3)
                        a5_core=-p_plus_q[:,e]*p2*self._mix(P_p[:,j,f],L_p[:,j,f],Ad_pq_a5)+p[:,e]*pq2*self._mix(P_pq[:,j,f],L_pq[:,j,f],Ad_p_a5)
                        a2[:,a,j,e]+=a2_core*Pfa_q
                        a3[:,a,j,e]+=a3_core*Pfa_q
                        a5[:,a,j,e]+=a5_core*P_pq[:,f,a]

        c1=np.sum(a1*a2[None,...],axis=(2,3,4))
        c2=np.sum(a1*a3[None,...],axis=(2,3,4))
        c3=np.sum(a4*a2[None,...],axis=(2,3,4))
        c4=np.sum(a4*a5[None,...]+a3[None,...]*a6,axis=(2,3,4))
        c5=np.sum(a1*a5[None,...],axis=(2,3,4))
        c6=np.sum(a6*a2[None,...],axis=(2,3,4))
        return c1,c2,c3,c4,c5,c6
    
class WetterichSolver:
    def __init__(self,flow,q_cutoff_factor=3.0,flow_variable="s",eps=1e-8,comm=MPI.COMM_WORLD):
        self.flow=flow
        self.q_cutoff_factor=float(q_cutoff_factor)
        self.flow_variable=flow_variable
        self.eps=float(eps)
        if self.flow_variable not in {"s","k"}: raise ValueError("flow_variable must be 's' or 'k'.")
        self.comm=comm
        self.world_rank=comm.Get_rank()
        self.world_size=comm.Get_size()
        self.node_comm=comm.Split_type(MPI.COMM_TYPE_SHARED,key=self.world_rank)   # intra node communicator
        self.node_rank=self.node_comm.Get_rank()
        self.node_size=self.node_comm.Get_size()
        self.is_node_leader=self.node_rank==0
        self.leader_comm=comm.Split(0 if self.is_node_leader else MPI.UNDEFINED,key=self.world_rank)  # inter node leader communicator
        if self.is_node_leader:
            self.leader_rank=self.leader_comm.Get_rank()
            self.number_nodes=self.leader_comm.Get_size()
        else:
            self.leader_rank=None
            self.number_nodes=None

    @staticmethod
    def _trap(n):
        w=np.ones(n,dtype=np.float64)
        if n>1: w[0]=w[-1]=0.5
        return w

    def internal_grids(self,k_rg,Nq_int,Nomega_int,omega_external):
        if Nq_int<2 or Nomega_int<2: raise ValueError("Nq_int and Nomega_int must both be at least 2.")
        k_rg=float(k_rg)
        q_max=self.q_cutoff_factor*k_rg
        q_grid=np.linspace(-q_max,q_max,Nq_int,dtype=np.float64)
        dq=q_grid[1]-q_grid[0]
        q_weights=self._trap(Nq_int)
        omega_external=np.asarray(omega_external,dtype=np.float64)
        Omega_lim=np.max(np.abs(omega_external))+10.0*k_rg**(2/3)
        Omega_grid=np.linspace(-Omega_lim,Omega_lim,Nomega_int,dtype=np.float64)
        dOmega=Omega_grid[1]-Omega_grid[0]
        Omega_weights=self._trap(Nomega_int)
        return q_grid,Omega_grid,q_weights,Omega_weights,dq,dOmega

    def _internal_batch(self,start,stop,q_grid,Omega_grid,q_weights,Omega_weights,dq,dOmega):
        Nq=q_grid.size
        Nomega=Omega_grid.size
        idx=np.arange(start,stop,dtype=np.int64)
        iw=idx%Nomega
        tmp=idx//Nomega
        iz=tmp%Nq
        tmp//=Nq
        iy=tmp%Nq
        ix=tmp//Nq
        q=np.column_stack((q_grid[ix],q_grid[iy],q_grid[iz]))
        Omega=Omega_grid[iw]
        weights=q_weights[ix]*q_weights[iy]*q_weights[iz]*Omega_weights[iw]
        weights*=dq**3*dOmega/(2.0*np.pi)**4
        return q,Omega,weights
    
    def _dR(self,q,k_rg):
        value=self.flow.dRds_scalar(q,k_rg)
        if self.flow_variable=="k": value/=float(k_rg)
        return value

    def _dN(self,q,k_rg):
        value=self.flow.dNkappads_scalar(q,k_rg)
        if self.flow_variable=="k": value/=float(k_rg)
        return value

    def direct_integrands(self,vc,p,omega,q,Omega,k_rg):
        p=np.asarray(p,dtype=np.float64)
        omega=np.asarray(omega,dtype=np.float64)
        q=np.asarray(q,dtype=np.float64)
        Omega=np.asarray(Omega,dtype=np.float64)
        if p.ndim!=2 or q.ndim!=2: raise ValueError("p and q must have shape (B,d).")
        if omega.ndim!=1 or Omega.ndim!=1: raise ValueError("omega and Omega must have shape (B,).")
        if p.shape!=q.shape: raise ValueError("p and q must have identical shapes.")
        if not(p.shape[0]==omega.size==Omega.size): raise ValueError("p,q,omega and Omega must have the same flattened batch size.")
        _,d_space=q.shape
        p_plus_q=p+q
        q2=np.einsum("bi,bi->b",q,q)
        pq2=np.einsum("bi,bi->b",p_plus_q,p_plus_q)
        valid=(q2>=self.eps)&(pq2>=self.eps)
        safe_q_vector=np.zeros(d_space,dtype=np.float64)
        safe_q_vector[0]=max(1.0,float(k_rg))
        q_safe=np.where(valid[:,None],q,safe_q_vector[None,:])
        p_plus_q_safe=p+q_safe
        shifted_frequency=omega+Omega

        Guu_q,Guubar_q=vc.G_uu_and_uubar(q_safe,Omega,k_rg)
        _,Guubar_q_bar=vc.G_uu_and_uubar(q_safe,-Omega,k_rg)
        Guu_pq_prime,Guubar_pq_prime=vc.G_uu_and_uubar(p_plus_q_safe,shifted_frequency,k_rg)
        _,Guubar_pq_bar_prime=vc.G_uu_and_uubar(p_plus_q_safe,-shifted_frequency,k_rg)
        dR=self._dR(q_safe,k_rg)
        dN=self._dN(q_safe,k_rg)

        c1_4_nu,c2_4_nu=vc.coefficients_nu_four_point(p,q_safe,omega,Omega)
        c1_3_nu,c2_3_nu,c3_3_nu,c4_3_nu=vc.coefficients_nu_three_point(p,q_safe,omega,Omega)

        trace4_nu=dR[None,:]*(c1_4_nu*(Guubar_q_bar*Guu_q+Guu_q*Guubar_q)[None,:]+c2_4_nu*(Guubar_q_bar**2+Guubar_q**2)[None,:])-2.0*dN[None,:]*c1_4_nu*(Guubar_q_bar*Guubar_q)[None,:]

        trace3_nu_1=c1_3_nu*(Guubar_pq_bar_prime*(Guu_q*Guubar_q_bar+Guubar_q*Guu_q))[None,:]
        trace3_nu_2=c2_3_nu*(Guubar_pq_prime*Guubar_q**2+Guubar_pq_bar_prime*Guubar_q_bar**2)[None,:]
        trace3_nu_3=c3_3_nu*(Guubar_pq_bar_prime*Guubar_q**2)[None,:]
        trace3_nu_4=c4_3_nu*(Guu_pq_prime*Guubar_q**2)[None,:]
        trace3_nu=dR[None,:]*(trace3_nu_1+trace3_nu_2+trace3_nu_3+trace3_nu_4)-2.0*dN[None,:]*c1_3_nu*(Guubar_q_bar*Guubar_q*Guubar_pq_bar_prime)[None,:]
        rhs_nu=np.where(valid[None,:],-0.5*trace4_nu+trace3_nu,0.0)

        a_four_d=vc.coefficient_d_four_point(p,q_safe,omega,Omega)
        c1_3_d,c2_3_d,c3_3_d,c4_3_d,c5_3_d,c6_3_d=vc.products_d_three_point(p,q_safe,omega,Omega)

        b_d=dR*Guubar_q_bar*Guu_q+dR*Guu_q*Guubar_q-2.0*dN*Guubar_q_bar*Guubar_q
        trace4_d=a_four_d*b_d[None,:]

        trace3_d_1=c1_3_d*b_d[None,:]*Guu_pq_prime[None,:]
        trace3_d_2=c2_3_d*dR[None,:]*(Guu_pq_prime*Guubar_q_bar**2)[None,:]
        trace3_d_3=c3_3_d*dR[None,:]*(Guubar_q**2*Guu_pq_prime)[None,:]
        trace3_d_4=c4_3_d*dR[None,:]*(Guubar_pq_prime*Guubar_q**2+Guubar_pq_bar_prime*Guubar_q_bar**2)[None,:]
        trace3_d_5=c5_3_d*Guubar_pq_prime[None,:]*b_d[None,:]
        trace3_d_6=c6_3_d*Guubar_pq_bar_prime[None,:]*b_d[None,:]
        trace3_d=trace3_d_1+trace3_d_2+trace3_d_3+trace3_d_4+trace3_d_5+trace3_d_6
        rhs_d=np.where(valid[None,:],-0.5*trace4_d+trace3_d,0.0)
        return rhs_nu,rhs_d

    def projected_rhs_at_points(self,vc,p_external,omega_external,k_rg,Nq_int,Nomega_int,external_batch_size,internal_batch_size):
        p_external=np.asarray(p_external,dtype=np.float64)
        omega_external=np.asarray(omega_external,dtype=np.float64)
        if p_external.ndim!=2 or p_external.shape[1]!=3: raise ValueError("p_external must have shape (E,3).")
        if omega_external.ndim!=1 or omega_external.size!=p_external.shape[0]: raise ValueError("omega_external must have shape (E,).")
        if external_batch_size<1 or internal_batch_size<1: raise ValueError("Batch sizes must be positive.")

        number_external=p_external.shape[0]
        q_grid,Omega_grid,q_weights,Omega_weights,dq,Omega_max=self.internal_grids(k_rg,Nq_int,Nomega_int,omega_external)
        number_internal=q_grid.size**3*Omega_grid.size
        number_external_batches=(number_external+external_batch_size-1)//external_batch_size
        number_internal_batches=(number_internal+internal_batch_size-1)//internal_batch_size
        total_tiles=number_external_batches*number_internal_batches

        local_rhs_nu=np.zeros((2,number_external),dtype=np.complex128)
        local_rhs_d=np.zeros((2,number_external),dtype=np.complex128)

        t_start=time.perf_counter()
        for tile in range(self.world_rank,total_tiles,self.world_size): # Each MPI rank independently loops only through the tiles assigned to that rank. It is vectorisation over the ranks
            if self.world_rank==0 and ((tile//self.world_size)%10==0):
                print(f"  tile {tile}/{total_tiles}, elapsed {time.perf_counter()-t_start:.1f}s",flush=True)
            external_batch=tile//number_internal_batches
            internal_batch=tile%number_internal_batches
            external_start=external_batch*external_batch_size
            external_stop=min(external_start+external_batch_size,number_external)
            internal_start=internal_batch*internal_batch_size
            internal_stop=min(internal_start+internal_batch_size,number_internal)

            p_chunk=p_external[external_start:external_stop]
            omega_chunk=omega_external[external_start:external_stop]
            q_chunk,Omega_chunk,weight_chunk=self._internal_batch(internal_start,internal_stop,q_grid,Omega_grid,q_weights,Omega_weights,dq,Omega_max)

            number_external_chunk=external_stop-external_start
            number_internal_chunk=internal_stop-internal_start

            p_pair=np.repeat(p_chunk,number_internal_chunk,axis=0)
            omega_pair=np.repeat(omega_chunk,number_internal_chunk)
            q_pair=np.tile(q_chunk,(number_external_chunk,1))
            Omega_pair=np.tile(Omega_chunk,number_external_chunk)

            rhs_nu_pair,rhs_d_pair=self.direct_integrands(vc,p_pair,omega_pair,q_pair,Omega_pair,k_rg)
            rhs_nu_pair=rhs_nu_pair.reshape(2,number_external_chunk,number_internal_chunk)
            rhs_d_pair=rhs_d_pair.reshape(2,number_external_chunk,number_internal_chunk)

            local_rhs_nu[:,external_start:external_stop]+=np.sum(rhs_nu_pair*weight_chunk[None,None,:],axis=2)  # if for this speciic rank, belonging to a specifci node, theexternal points which are not covered here, they are left zero.
            local_rhs_d[:,external_start:external_stop]+=np.sum(rhs_d_pair*weight_chunk[None,None,:],axis=2)

        if self.is_node_leader:
            node_rhs_nu=np.empty_like(local_rhs_nu)
            node_rhs_d=np.empty_like(local_rhs_d)
        else:
            node_rhs_nu=None
            node_rhs_d=None

        self.node_comm.Reduce(local_rhs_nu,node_rhs_nu,op=MPI.SUM,root=0)  # intra node addition. Local_rhs_nu is a matrix of ext_p cross ext_omega
        self.node_comm.Reduce(local_rhs_d,node_rhs_d,op=MPI.SUM,root=0)   # intra node addition

        if self.is_node_leader:
            self.leader_comm.Allreduce(MPI.IN_PLACE,node_rhs_nu,op=MPI.SUM)  #internode addition
            self.leader_comm.Allreduce(MPI.IN_PLACE,node_rhs_d,op=MPI.SUM)
            return node_rhs_nu,node_rhs_d

        return None,None
    

class DimensionlessFRGSolver:
    def __init__(self,wetterich,p_hat_grid,omega_hat_grid,k_grid,h_nu_initial,h_d_initial):
        self.wetterich=wetterich
        self.flow=wetterich.flow
        self.p_hat_grid=np.asarray(p_hat_grid,dtype=np.float64)
        self.omega_hat_grid=np.asarray(omega_hat_grid,dtype=np.float64)
        self.k_grid=np.asarray(k_grid,dtype=np.float64)
        self.eta_nu=float(self.flow.eta_nu)
        self.eta_D=float(self.flow.eta_D)
        self.eps=float(self.wetterich.eps)
        self.Nk=self.k_grid.size
        self.Np=self.p_hat_grid.size
        self.Nw=self.omega_hat_grid.size
        if self.p_hat_grid.ndim!=1 or self.omega_hat_grid.ndim!=1 or self.k_grid.ndim!=1: raise ValueError("p_hat_grid,omega_hat_grid and k_grid must be one-dimensional.")
        if self.Np<3 or self.Nw<3: raise ValueError("p_hat_grid and omega_hat_grid must contain at least 3 points.")
        if self.Nk<2: raise ValueError("k_grid must contain at least 2 points.")
        if np.any(self.p_hat_grid<=0): raise ValueError("p_hat_grid must be positive.")
        if np.any(self.k_grid<=0): raise ValueError("k_grid must be positive.")
        if not np.all(np.diff(self.p_hat_grid)>0): raise ValueError("p_hat_grid must be strictly increasing.")
        if not np.all(np.diff(self.omega_hat_grid)>0): raise ValueError("omega_hat_grid must be strictly increasing.")
        self.comm=self.wetterich.comm
        self.world_rank=self.wetterich.world_rank
        self.world_size=self.wetterich.world_size
        self.node_comm=self.wetterich.node_comm
        self.node_rank=self.wetterich.node_rank
        self.node_size=self.wetterich.node_size
        self.is_node_leader=self.wetterich.is_node_leader
        self.leader_comm=self.wetterich.leader_comm
        self._allocate_shared_state()
        self._initialize_shared_state(h_nu_initial,h_d_initial)
        self._allocate_history()
        self._prepare_initial_dimensionful_state()
        self._store_state_history(0)

    def _sectorize(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim==2: x=np.stack((x,x),axis=0)
        if x.shape!=(2,self.Np,self.Nw): raise ValueError(f"State must have shape {(2,self.Np,self.Nw)}.")
        return x

    def _allocate_shared_state(self):
        shape=(8,2,self.Np,self.Nw)
        dtype=np.dtype(np.float64)
        nbytes=int(np.prod(shape))*dtype.itemsize if self.node_rank==0 else 0   # only the node leader allocates memory, others allocate 0 bytes
        self.state_win=MPI.Win.Allocate_shared(nbytes,dtype.itemsize,comm=self.node_comm)
        self.state_win.Lock_all()
        buf,itemsize=self.state_win.Shared_query(0)
        if itemsize!=dtype.itemsize: raise RuntimeError("Unexpected shared-memory item size.")
        self.shared_state=np.ndarray(buffer=buf,dtype=dtype,shape=shape)
        self.h_nu_current=self.shared_state[0]
        self.h_d_current=self.shared_state[1]
        self.h_nu_next=self.shared_state[2]
        self.h_d_next=self.shared_state[3]
        self.f_nu_current=self.shared_state[4]
        self.f_d_current=self.shared_state[5]
        self.f_nu_next=self.shared_state[6]
        self.f_d_next=self.shared_state[7]
        if self.node_rank==0: self.shared_state.fill(0.0)
        self.state_win.Sync()
        self.node_comm.Barrier()
        self.state_win.Sync()

    def _initialize_shared_state(self,h_nu_initial,h_d_initial):
        if self.world_rank==0:
            self.h_nu_current[:]=self._sectorize(h_nu_initial)
            self.h_d_current[:]=self._sectorize(h_d_initial)
        if self.is_node_leader:
            self.leader_comm.Bcast(self.h_nu_current,root=0)
            self.leader_comm.Bcast(self.h_d_current,root=0)
        self.state_win.Sync()
        self.node_comm.Barrier()
        self.state_win.Sync()

    def _allocate_history(self):
        shape=(self.Nk,2,self.Np,self.Nw)
        if self.world_rank==0:
            self.h_nu_history=np.empty(shape,dtype=np.float64)
            self.h_d_history=np.empty(shape,dtype=np.float64)
            self.f_nu_history=np.empty(shape,dtype=np.float64)
            self.f_d_history=np.empty(shape,dtype=np.float64)
            self.source_nu_history=np.full(shape,np.nan,dtype=np.float64)
            self.source_d_history=np.full(shape,np.nan,dtype=np.float64)
            self.dh_nu_ds_history=np.full(shape,np.nan,dtype=np.float64)
            self.dh_d_ds_history=np.full(shape,np.nan,dtype=np.float64)
            self.p_dim_history=np.empty((self.Nk,self.Np),dtype=np.float64)
            self.omega_dim_history=np.empty((self.Nk,self.Nw),dtype=np.float64)
        else:
            self.h_nu_history=None
            self.h_d_history=None
            self.f_nu_history=None
            self.f_d_history=None
            self.source_nu_history=None
            self.source_d_history=None
            self.dh_nu_ds_history=None
            self.dh_d_ds_history=None
            self.p_dim_history=None
            self.omega_dim_history=None

    def _dimensionful_coordinates(self,k_rg):
        nu=self.flow.nu_k(k_rg)
        p_dim=k_rg*self.p_hat_grid
        omega_dim=nu*k_rg**2*self.omega_hat_grid
        return p_dim,omega_dim

    def _reconstruct_dimensionful(self,h_nu,h_d,f_nu,f_d,k_rg):
        nu=self.flow.nu_k(k_rg)
        D=self.flow.D_k(k_rg)
        f_nu[:]=nu*h_nu
        f_d[:]=k_rg**2*D*h_d

    def _prepare_initial_dimensionful_state(self):
        k_rg=float(self.k_grid[0])
        if self.is_node_leader:
            self._reconstruct_dimensionful(self.h_nu_current,self.h_d_current,self.f_nu_current,self.f_d_current,k_rg)
            self.state_win.Sync()
        self.node_comm.Barrier()
        self.state_win.Sync()

    def _external_points(self,p_dim,omega_dim):
        p_mesh,omega_mesh=np.meshgrid(p_dim,omega_dim,indexing="ij")
        p_scalar=p_mesh.ravel()
        omega_external=omega_mesh.ravel()
        p_external=np.zeros((p_scalar.size,3),dtype=np.float64)
        p_external[:,2]=p_scalar
        return p_external,omega_external

    def _dimensional_flow(self,rhs_nu,rhs_d,p_dim,k_rg):
        p2=p_dim[None,:,None]**2
        traces=np.asarray([2.0,1.0],dtype=np.float64)[:,None,None]
        df_nu_ds=np.real(rhs_nu/(traces*p2))
        df_d_ds=np.real(rhs_d/(traces*p2))
        if self.wetterich.flow_variable=="k":
            df_nu_ds*=k_rg
            df_d_ds*=k_rg
        return df_nu_ds,df_d_ds

    def _dimensionless_sources(self,df_nu_ds,df_d_ds,k_rg):
        nu=self.flow.nu_k(k_rg)
        D=self.flow.D_k(k_rg)
        source_nu=df_nu_ds/nu
        source_d=df_d_ds/(k_rg**2*D)
        return source_nu,source_d

    def _dimensionless_rhs(self,source_nu,source_d):
        dhnu_dp=np.gradient(self.h_nu_current,self.p_hat_grid,axis=1,edge_order=2)
        dhnu_dw=np.gradient(self.h_nu_current,self.omega_hat_grid,axis=2,edge_order=2)
        dhd_dp=np.gradient(self.h_d_current,self.p_hat_grid,axis=1,edge_order=2)
        dhd_dw=np.gradient(self.h_d_current,self.omega_hat_grid,axis=2,edge_order=2)
        p_hat=self.p_hat_grid[None,:,None]
        omega_hat=self.omega_hat_grid[None,None,:]
        dh_nu_ds=self.eta_nu*self.h_nu_current+p_hat*dhnu_dp+(2.0-self.eta_nu)*omega_hat*dhnu_dw+source_nu
        dh_d_ds=(self.eta_D-2.0)*self.h_d_current+p_hat*dhd_dp+(2.0-self.eta_nu)*omega_hat*dhd_dw+source_d
        return dh_nu_ds,dh_d_ds

    def _update_next_state(self,nk,source_nu,source_d):
        dh_nu_ds,dh_d_ds=self._dimensionless_rhs(source_nu,source_d)
        ds=np.log(self.k_grid[nk+1]/self.k_grid[nk])
        self.h_nu_next[:]=self.h_nu_current+ds*dh_nu_ds
        self.h_d_next[:]=self.h_d_current+ds*dh_d_ds
        k_next=float(self.k_grid[nk+1])
        self._reconstruct_dimensionful(self.h_nu_next,self.h_d_next,self.f_nu_next,self.f_d_next,k_next)
        return dh_nu_ds,dh_d_ds,ds

    def _swap_buffers(self):
        self.h_nu_current,self.h_nu_next=self.h_nu_next,self.h_nu_current
        self.h_d_current,self.h_d_next=self.h_d_next,self.h_d_current
        self.f_nu_current,self.f_nu_next=self.f_nu_next,self.f_nu_current
        self.f_d_current,self.f_d_next=self.f_d_next,self.f_d_current

    def _store_state_history(self,nk):
        if self.world_rank!=0: return
        k_rg=float(self.k_grid[nk])
        p_dim,omega_dim=self._dimensionful_coordinates(k_rg)
        self.h_nu_history[nk]=self.h_nu_current
        self.h_d_history[nk]=self.h_d_current
        self.f_nu_history[nk]=self.f_nu_current
        self.f_d_history[nk]=self.f_d_current
        self.p_dim_history[nk]=p_dim
        self.omega_dim_history[nk]=omega_dim

    def _store_flow_history(self,nk,source_nu,source_d,dh_nu_ds,dh_d_ds):
        if self.world_rank!=0: return
        self.source_nu_history[nk]=source_nu
        self.source_d_history[nk]=source_d
        self.dh_nu_ds_history[nk]=dh_nu_ds
        self.dh_d_ds_history[nk]=dh_d_ds

    def solve(self,Nq_int,Nomega_int,external_batch_size=4,internal_batch_size=2048,show_progress=True):
        ############### ext and int batch sizes are defined over here
        for nk in range(self.Nk-1):
            k_rg=float(self.k_grid[nk])
            p_dim,omega_dim=self._dimensionful_coordinates(k_rg)
            grid=FRGGrid(p_dim,omega_dim,self.f_nu_current,self.f_d_current,self.f_nu_next,self.f_d_next)
            vc=VerticesAndCoefficients(grid,self.flow,eps=self.eps,validate=False)
            p_external,omega_external=self._external_points(p_dim,omega_dim)
            rhs_nu_flat,rhs_d_flat=self.wetterich.projected_rhs_at_points(vc,p_external,omega_external,k_rg,Nq_int,Nomega_int,external_batch_size,internal_batch_size)

            if self.is_node_leader:
                rhs_nu=rhs_nu_flat.reshape(2,self.Np,self.Nw)
                rhs_d=rhs_d_flat.reshape(2,self.Np,self.Nw)
                df_nu_ds,df_d_ds=self._dimensional_flow(rhs_nu,rhs_d,p_dim,k_rg)
                source_nu,source_d=self._dimensionless_sources(df_nu_ds,df_d_ds,k_rg)
                dh_nu_ds,dh_d_ds,ds=self._update_next_state(nk,source_nu,source_d)
                self.state_win.Sync()
            else:
                source_nu=None
                source_d=None
                dh_nu_ds=None
                dh_d_ds=None
                ds=None

            if self.world_rank==0: self._store_flow_history(nk,source_nu,source_d,dh_nu_ds,dh_d_ds)

            self.node_comm.Barrier()
            self.state_win.Sync()
            self._swap_buffers()

            if self.world_rank==0:
                self._store_state_history(nk+1)
                if show_progress: print(f"RG step {nk+1}/{self.Nk-1},k={k_rg:.6g},ds={ds:.6g}",flush=True)

        self.comm.Barrier()
        return self.h_nu_history,self.h_d_history,self.f_nu_history,self.f_d_history,self.source_nu_history,self.source_d_history,self.dh_nu_ds_history,self.dh_d_ds_history,self.p_dim_history,self.omega_dim_history

    def free_shared_memory(self):
        self.node_comm.Barrier()
        self.state_win.Unlock_all()
        self.state_win.Free()

P_HAT_MIN=1e-3
P_HAT_MAX=50.0
OMEGA_HAT_MIN=-50.0
OMEGA_HAT_MAX=50.0
K_MAX=1.0
K_MIN=5e-2

NK=32
NQ_INT=32   # internal
NOMEGA_INT=32  #internal
EXTERNAL_BATCH_SIZE=4
INTERNAL_BATCH_SIZE= 32*2048    
NELL=200
NCURVES=6

EXPERIMENTS=[(40,40)]
OUTPUT_DIR="external_grid_convergence"

def I3(x):
    x=np.asarray(x,dtype=np.float64)
    out=np.zeros_like(x)
    small=np.abs(x)<1e-3
    xs=x[small]
    xl=x[~small]
    out[small]=-(2.0/15.0)*xs**2+(1.0/210.0)*xs**4
    out[~small]=4.0*(np.sin(xl)-xl*np.cos(xl)-xl**3/3.0)/xl**3
    return out

def compute_observables_at_k(solver,nk,Nell=200):
    k_rg=float(solver.k_grid[nk])
    p=np.asarray(solver.p_dim_history[nk],dtype=np.float64)
    omega=np.asarray(solver.omega_dim_history[nk],dtype=np.float64)
    f_nu=np.asarray(solver.f_nu_history[nk],dtype=np.float64)
    f_d=np.asarray(solver.f_d_history[nk],dtype=np.float64)

    grid=FRGGrid(p,omega,f_nu,f_d,f_nu,f_d)
    vc=VerticesAndCoefficients(grid,solver.flow,eps=solver.eps,validate=False)

    P,W=np.meshgrid(p,omega,indexing="ij")
    pvec=np.zeros(P.shape+(3,),dtype=np.float64)
    pvec[...,2]=P

    Guu,_=vc.G_uu_and_uubar(pvec,W,k_rg)
    Guu=np.real(Guu)

    C=np.trapz(Guu,omega,axis=1)/np.pi
    E_equal=2.0*C
    E3=4.0*np.pi*p**2*E_equal
    E3_scaled=k_rg**(5.0/3.0)*E3

    ell=np.geomspace(1.0/p[-1],1.0/p[0],Nell)
    ell_hat=k_rg*ell
    qell=p[:,None]*ell[None,:]

    gamma3=1.0/(2.0*np.pi**2)
    integrand=p[:,None]**2*C[:,None]*I3(qell)
    S2=-gamma3*np.trapz(integrand,p,axis=0)

    return {"k":k_rg,"p":p,"p_hat":p/k_rg,"omega":omega,"C":C,"E_equal":E_equal,"E3":E3,"E3_scaled":E3_scaled,"ell":ell,"ell_hat":ell_hat,"S2":np.real(S2)}

def compute_last_observables(solver,nlast=5,Nell=200):
    indices=np.arange(max(0,solver.Nk-nlast),solver.Nk)
    return [compute_observables_at_k(solver,int(nk),Nell) for nk in indices]

def save_field_data(solver,path):
    np.savez_compressed(path,
        k_grid=np.asarray(solver.k_grid),
        p_hat_grid=np.asarray(solver.p_hat_grid),
        omega_hat_grid=np.asarray(solver.omega_hat_grid),
        p_dim_history=np.asarray(solver.p_dim_history),
        omega_dim_history=np.asarray(solver.omega_dim_history),

        h_nu_T=np.asarray(solver.h_nu_history[:,T]),
        h_nu_L=np.asarray(solver.h_nu_history[:,L]),
        h_d_T=np.asarray(solver.h_d_history[:,T]),
        h_d_L=np.asarray(solver.h_d_history[:,L]),

        f_nu_T=np.asarray(solver.f_nu_history[:,T]),
        f_nu_L=np.asarray(solver.f_nu_history[:,L]),
        f_d_T=np.asarray(solver.f_d_history[:,T]),
        f_d_L=np.asarray(solver.f_d_history[:,L]),

        source_nu_T=np.asarray(solver.source_nu_history[:,T]),
        source_nu_L=np.asarray(solver.source_nu_history[:,L]),
        source_d_T=np.asarray(solver.source_d_history[:,T]),
        source_d_L=np.asarray(solver.source_d_history[:,L]),

        dh_nu_ds_T=np.asarray(solver.dh_nu_ds_history[:,T]),
        dh_nu_ds_L=np.asarray(solver.dh_nu_ds_history[:,L]),
        dh_d_ds_T=np.asarray(solver.dh_d_ds_history[:,T]),
        dh_d_ds_L=np.asarray(solver.dh_d_ds_history[:,L])
    )

def save_last5_observables(observables,folder):
    k=np.asarray([obs["k"] for obs in observables],dtype=np.float64)
    p=np.stack([obs["p"] for obs in observables],axis=0)
    p_hat=np.stack([obs["p_hat"] for obs in observables],axis=0)
    C=np.stack([obs["C"] for obs in observables],axis=0)
    E_equal=np.stack([obs["E_equal"] for obs in observables],axis=0)
    E3=np.stack([obs["E3"] for obs in observables],axis=0)
    E3_scaled=np.stack([obs["E3_scaled"] for obs in observables],axis=0)
    ell=np.stack([obs["ell"] for obs in observables],axis=0)
    ell_hat=np.stack([obs["ell_hat"] for obs in observables],axis=0)
    S2=np.stack([obs["S2"] for obs in observables],axis=0)

    np.savez_compressed(os.path.join(folder,"energy_structure_last5.npz"),k=k,p=p,p_hat=p_hat,C=C,E_equal=E_equal,E3=E3,E3_scaled=E3_scaled,ell=ell,ell_hat=ell_hat,S2=S2)

    with open(os.path.join(folder,"energy_last5.csv"),"w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["k","p","p_hat","C","E_equal","E3","E3_scaled"])
        for obs in observables:
            for p_i,p_hat_i,C_i,Eeq_i,E_i,Es_i in zip(obs["p"],obs["p_hat"],obs["C"],obs["E_equal"],obs["E3"],obs["E3_scaled"]): writer.writerow([obs["k"],p_i,p_hat_i,C_i,Eeq_i,E_i,Es_i])

    with open(os.path.join(folder,"structure_last5.csv"),"w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["k","ell","ell_hat","S2"])
        for obs in observables:
            for ell_i,ell_hat_i,S2_i in zip(obs["ell"],obs["ell_hat"],obs["S2"]): writer.writerow([obs["k"],ell_i,ell_hat_i,S2_i])
##############Plotting helper functions ####################

def near_zero_positive_index(omega):
    omega=np.asarray(omega)
    positive=np.where(omega>0.0)[0]
    return positive[np.argmin(omega[positive])]
def plot_energy_last5(obs,path):
    plt.figure(figsize=(8,6))
    for i,k in enumerate(obs["k"]): plt.loglog(obs["p_hat"][i],np.abs(obs["E3_scaled"][i]),"o-",label=fr"$k={k:.3g}$")
    x=obs["p_hat"][-1]
    y=obs["E3_scaled"][-1]
    mid=len(x)//2
    ref=max(abs(y[mid]),1e-30)*(x/x[mid])**(-5/3)
    plt.loglog(x,ref,"k--",linewidth=2,label=r"$\hat p^{-5/3}$")
    plt.xlabel(r"$\hat p$")
    plt.ylabel(r"$|k^{5/3}E^{(3)}(p)|$")
    plt.title("Energy spectrum: last five RG scales")
    plt.grid(True,which="both",alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path,dpi=200)
    plt.close()

def plot_structure_last5(obs,path):
    plt.figure(figsize=(8,6))
    for i,k in enumerate(obs["k"]): plt.loglog(obs["ell_hat"][i],np.abs(obs["S2"][i]),"o-",label=fr"$k={k:.3g}$")
    x=obs["ell_hat"][-1]
    y=obs["S2"][-1]
    mid=len(x)//2
    ref=max(abs(y[mid]),1e-30)*(x/x[mid])**(2/3)
    plt.loglog(x,ref,"k--",linewidth=2,label=r"$\hat\ell^{2/3}$")
    plt.xlabel(r"$\hat\ell$")
    plt.ylabel(r"$|S_2(\ell)|$")
    plt.title("Second-order structure function: last five RG scales")
    plt.grid(True,which="both",alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path,dpi=200)
    plt.close()

def get_fields(data):
    return [
        (data["h_nu_T"],r"$h^\nu_T$"),
        (data["h_nu_L"],r"$h^\nu_L$"),
        (data["h_d_T"],r"$h^D_T$"),
        (data["h_d_L"],r"$h^D_L$"),
        (data["f_nu_T"],r"$f^\nu_T$"),
        (data["f_nu_L"],r"$f^\nu_L$"),
        (data["f_d_T"],r"$f^D_T$"),
        (data["f_d_L"],r"$f^D_L$")
    ]

def plot_p0_omega_evolution(data,path):
    k=data["k_grid"]
    p_hat=data["p_hat_grid"]
    omega_hat=data["omega_hat_grid"]
    idx=np.unique(np.linspace(0,len(k)-1,NCURVES,dtype=int))
    fig,ax=plt.subplots(4,2,figsize=(13,15))
    ax=ax.ravel()
    for a,(field,title) in zip(ax,get_fields(data)):
        for nk in idx: a.plot(omega_hat,field[nk,0,:],label=fr"$k={k[nk]:.3g}$")
        a.set_title(title)
        a.set_xlabel(r"$\hat\omega$")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(fr"RG evolution at $\hat p={p_hat[0]:.3g}\approx0$")
    plt.tight_layout()
    plt.savefig(path,dpi=200)
    plt.close()

def plot_omega0_p_evolution(data,path):
    k=data["k_grid"]
    p_hat=data["p_hat_grid"]
    omega_hat=data["omega_hat_grid"]
    iw=near_zero_positive_index(omega_hat)
    idx=np.unique(np.linspace(0,len(k)-1,NCURVES,dtype=int))
    fig,ax=plt.subplots(4,2,figsize=(13,15))
    ax=ax.ravel()
    for a,(field,title) in zip(ax,get_fields(data)):
        for nk in idx: a.plot(p_hat,field[nk,:,iw],label=fr"$k={k[nk]:.3g}$")
        a.set_title(title)
        a.set_xlabel(r"$\hat p$")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(fr"RG evolution at nearest positive frequency $\hat\omega={omega_hat[iw]:.4g}$")
    plt.tight_layout()
    plt.savefig(path,dpi=200)
    plt.close()

def interp2(p,w,z,pref,wref):
    f=RegularGridInterpolator((p,w),z,bounds_error=False,fill_value=None)
    P,W=np.meshgrid(pref,wref,indexing="ij")
    return f(np.column_stack((P.ravel(),W.ravel()))).reshape(P.shape)

def rel_l2(x,ref):
    return np.linalg.norm(x-ref)/(np.linalg.norm(ref)+1e-30)

##########experiments run################


comm=MPI.COMM_WORLD
rank=comm.Get_rank()

if rank==0: os.makedirs(OUTPUT_DIR,exist_ok=True)
comm.Barrier()

flow=FlowParameters(nu0=1.0,D0=1.0,k0=1.0,eta_nu=4.0/3.0,eta_D=3.0,a=3.5)
wetterich=WetterichSolver(flow,q_cutoff_factor=3.0,flow_variable="s",eps=1e-8,comm=comm)

import socket

print(
    f"world_rank={wetterich.world_rank}, "
    f"world_size={wetterich.world_size}, "
    f"host={socket.gethostname()}, "
    f"node_rank={wetterich.node_rank}, "
    f"node_size={wetterich.node_size}",
    flush=True
)

if rank==0:
    print(f"Total MPI ranks: {wetterich.world_size}",flush=True)

k_grid=np.geomspace(K_MAX,K_MIN,NK)

summaries={}

for iexp,(Np_ext,Nomega_ext) in enumerate(EXPERIMENTS,1):
    label=f"Np{Np_ext}_Nw{Nomega_ext}"
    exp_dir=os.path.join(OUTPUT_DIR,f"exp_{iexp:02d}_{label}")

    if rank==0:
        os.makedirs(exp_dir,exist_ok=True)
        print("\n"+"="*80,flush=True)
        print(f"Experiment {iexp}/{len(EXPERIMENTS)}: {label}",flush=True)
        print("="*80,flush=True)

    comm.Barrier()

    p_hat_grid=np.linspace(P_HAT_MIN,P_HAT_MAX,Np_ext,dtype=np.float64)
    omega_hat_grid=np.linspace(OMEGA_HAT_MIN,OMEGA_HAT_MAX,Nomega_ext,dtype=np.float64)

    h_nu_initial=np.ones((2,Np_ext,Nomega_ext),dtype=np.float64)
    h_d_initial=np.zeros((2,Np_ext,Nomega_ext),dtype=np.float64)

    solver=DimensionlessFRGSolver(
        wetterich,
        p_hat_grid,
        omega_hat_grid,
        k_grid,
        h_nu_initial,
        h_d_initial
    )

    start=time.perf_counter()

    solver.solve(
        NQ_INT,
        NOMEGA_INT,
        external_batch_size=EXTERNAL_BATCH_SIZE,
        internal_batch_size=INTERNAL_BATCH_SIZE,
        show_progress=(rank==0)
    )

    comm.Barrier()

    if rank==0:
        elapsed=time.perf_counter()-start

        observables=compute_last_observables(solver,5)

        save_field_data(
            solver,
            os.path.join(exp_dir,"fields_sources.npz")
        )

        save_last5_observables(
            observables,
            exp_dir
        )

        with open(os.path.join(exp_dir,"runtime.txt"),"w") as f:
            f.write(f"{elapsed:.8f}\n")

        print(f"{label} completed in {elapsed:.2f} s",flush=True)

    comm.Barrier()

    solver.free_shared_memory()
    del solver

    comm.Barrier()
def generate_all_plots(output_dir=OUTPUT_DIR,experiments=EXPERIMENTS):
    summaries={}

    for iexp,(Np,Nw) in enumerate(experiments,1):
        label=f"Np{Np}_Nw{Nw}"
        folder=os.path.join(output_dir,f"exp_{iexp:02d}_{label}")
        fields=np.load(os.path.join(folder,"fields_sources.npz"))
        obs=np.load(os.path.join(folder,"energy_structure_last5.npz"))

        plot_energy_last5(obs,os.path.join(folder,"energy_last5.png"))
        plot_structure_last5(obs,os.path.join(folder,"structure_last5.png"))
        plot_p0_omega_evolution(fields,os.path.join(folder,"evolution_p0_omega.png"))
        plot_omega0_p_evolution(fields,os.path.join(folder,"evolution_omega0_p.png"))

        summaries[label]={
            "Np":Np,
            "Nw":Nw,
            "p_hat":fields["p_hat_grid"].copy(),
            "omega_hat":fields["omega_hat_grid"].copy(),
            "h_nu_T":fields["h_nu_T"][-1].copy(),
            "h_nu_L":fields["h_nu_L"][-1].copy(),
            "h_d_T":fields["h_d_T"][-1].copy(),
            "h_d_L":fields["h_d_L"][-1].copy(),
            "f_nu_T":fields["f_nu_T"][-1].copy(),
            "f_nu_L":fields["f_nu_L"][-1].copy(),
            "f_d_T":fields["f_d_T"][-1].copy(),
            "f_d_L":fields["f_d_L"][-1].copy(),
            "E_p_hat":obs["p_hat"][-1].copy(),
            "E":obs["E3_scaled"][-1].copy(),
            "ell_hat":obs["ell_hat"][-1].copy(),
            "S2":obs["S2"][-1].copy()
        }

        fields.close()
        obs.close()

    comparison_dir=os.path.join(output_dir,"comparison")
    os.makedirs(comparison_dir,exist_ok=True)

    field_specs=[
        ("h_nu_T",r"$h^\nu_T$"),
        ("h_nu_L",r"$h^\nu_L$"),
        ("h_d_T",r"$h^D_T$"),
        ("h_d_L",r"$h^D_L$"),
        ("f_nu_T",r"$f^\nu_T$"),
        ("f_nu_L",r"$f^\nu_L$"),
        ("f_d_T",r"$f^D_T$"),
        ("f_d_L",r"$f^D_L$")
    ]

    fig,ax=plt.subplots(4,2,figsize=(13,15))
    ax=ax.ravel()
    for a,(name,title) in zip(ax,field_specs):
        for label,data in summaries.items():
            iw=near_zero_positive_index(data["omega_hat"])
            a.plot(data["p_hat"],data[name][:,iw],label=fr"{label}, $\hat\omega={data['omega_hat'][iw]:.3g}$")
        a.set_title(title)
        a.set_xlabel(r"$\hat p$")
        a.grid(alpha=0.3)

    ax[0].legend(fontsize=8)
    fig.suptitle(r"External-grid comparison at final $k$: nearest positive $\hat\omega$ to zero")
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir,"cross_final_nearzero_omega_p_all8.png"),dpi=200)
    plt.close()


    fig,ax=plt.subplots(4,2,figsize=(13,15))
    ax=ax.ravel()
    for a,(name,title) in zip(ax,field_specs):
        for label,data in summaries.items(): a.plot(data["omega_hat"],data[name][0,:],label=label)
        a.set_title(title)
        a.set_xlabel(r"$\hat\omega$")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(r"External-grid comparison at final $k$: $\hat p\simeq0$")
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir,"cross_final_p0_omega_all8.png"),dpi=200)
    plt.close()

    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for label,data in summaries.items():
        ax[0].loglog(data["E_p_hat"],np.abs(data["E"]),label=label)
        ax[1].loglog(data["ell_hat"],np.abs(data["S2"]),label=label)
    ax[0].set_xlabel(r"$\hat p$")
    ax[0].set_ylabel(r"$|k^{5/3}E^{(3)}|$")
    ax[0].set_title("Final energy spectrum")
    ax[0].grid(True,which="both",alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel(r"$\hat\ell$")
    ax[1].set_ylabel(r"$|S_2|$")
    ax[1].set_title("Final second-order structure function")
    ax[1].grid(True,which="both",alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir,"cross_final_energy_structure.png"),dpi=200)
    plt.close()

    reference_label=f"Np{experiments[-1][0]}_Nw{experiments[-1][1]}"
    ref=summaries[reference_label]
    rows=[]

    for label,data in summaries.items():
        errors=[]
        for name,_ in field_specs:
            z=interp2(data["p_hat"],data["omega_hat"],data[name],ref["p_hat"],ref["omega_hat"])
            errors.append(rel_l2(z,ref[name]))

        E=np.interp(ref["E_p_hat"],data["E_p_hat"],data["E"])
        S2=np.interp(ref["ell_hat"],data["ell_hat"],data["S2"])

        errors.append(rel_l2(E,ref["E"]))
        errors.append(rel_l2(S2,ref["S2"]))

        rows.append([label,data["Np"],data["Nw"],*errors])

    with open(os.path.join(comparison_dir,"convergence_errors.csv"),"w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["experiment","Np","Nomega","hnu_T","hnu_L","hD_T","hD_L","fnu_T","fnu_L","fD_T","fD_L","energy","S2"])
        writer.writerows(rows)

    names=[r"$h^\nu_T$",r"$h^\nu_L$",r"$h^D_T$",r"$h^D_L$",r"$f^\nu_T$",r"$f^\nu_L$",r"$f^D_T$",r"$f^D_L$","Energy",r"$S_2$"]
    labels=[r[0] for r in rows]
    x=np.arange(len(rows))

    plt.figure(figsize=(11,7))
    for j,name in enumerate(names): plt.semilogy(x,[max(r[3+j],1e-16) for r in rows],"o-",label=name)
    plt.xticks(x,labels,rotation=35)
    plt.ylabel("Relative L2 error vs finest grid")
    plt.title("External-grid convergence")
    plt.grid(True,which="both",alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir,"convergence_errors.png"),dpi=200)
    plt.close()

    print("All plots generated.",flush=True)
    return summaries,rows
########Note that for compring the p evolution plots at a fixed omega close to zero, the specific omega is different for different external grids, so the comparison is not exact.

if rank==0:
    summaries,convergence_rows=generate_all_plots()