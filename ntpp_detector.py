# Copyright (c) 2026 The Regents of the University of California
# SPDX-License-Identifier: BSD-3-Clause
"""Neural temporal point process (NTPP) detection and correction of heartbeat errors.

A GRU encodes the history of RR intervals and outputs a lognormal mixture for the next
interval. Each beat is tested against four error hypotheses (extra, missed, misplaced, two
misplaced), and a correction is applied only if it raises the likelihood of the following
intervals by a margin. The decision framework follows

    L. Citi, E. N. Brown, and R. Barbieri, "A real-time automated point-process method for the
    detection and correction of erroneous and ectopic heartbeats," IEEE Trans. Biomed. Eng.,
    vol. 59, no. 10, pp. 2828-2837, 2012.

The defaults are the settings used in the accompanying paper.
"""

import argparse
import inspect
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import median_filter
from scipy.stats import median_abs_deviation

CODE_NORMAL = 0
CODE_INSERTED = 1
CODE_REMOVED = 2
CODE_MOVED = 3
CODE_TWO_MOVED = 4
CODE_PREPROC = 32
CODE_GAP = 64

CODE_NAMES = {
    CODE_NORMAL: "normal",
    CODE_INSERTED: "inserted (missed beat)",
    CODE_REMOVED: "removed (extra beat)",
    CODE_MOVED: "moved (misplaced beat)",
    CODE_TWO_MOVED: "moved (two misplaced beats)",
    CODE_PREPROC: "removed during burn-in",
    CODE_GAP: "first beat after an unfilled gap",
}

_SYNTHETIC_CODES = {CODE_INSERTED, CODE_MOVED, CODE_TWO_MOVED}
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class BeatNode:
    """A beat time in seconds with its correction code."""

    def __init__(self, time, code=CODE_NORMAL):
        self.time = time
        self.code = code
        self.next = None
        self.prev = None


def clamp_preserve_gradients(x, lo, hi):
    """Clamp with a straight-through gradient."""
    return x + (x.clamp(lo, hi) - x).detach()


def ln_moments(mu, sigma):
    """Mean and variance of a lognormal, elementwise."""
    m = torch.exp(mu + 0.5 * sigma**2)
    v = torch.expm1(sigma**2) * m**2
    return m, v


def fenton_wilkinson(mean, var):
    """Lognormal parameters (mu, sigma) matching a given mean and variance."""
    mean = mean.clamp_min(1e-8)
    s2 = torch.log1p(var.clamp_min(0.0) / mean**2).clamp_min(1e-10)
    return torch.log(mean) - 0.5 * s2, torch.sqrt(s2)


def mix_logpdf(x, logpi, mu, sigma):
    """Log-density of a lognormal mixture. x: (...), parameters: (..., K)."""
    lx = torch.log(x.clamp_min(1e-6)).unsqueeze(-1)
    z = (lx - mu) / sigma
    comp = logpi - torch.log(sigma) - _LOG_SQRT_2PI - 0.5 * z * z - lx
    return torch.logsumexp(comp, dim=-1)


class MixtureOfLogNormalsGRU(nn.Module):
    """GRU over standardized log RR intervals with a lognormal mixture head."""

    def __init__(
        self,
        hidden_dim=64,
        n_components=8,
        min_log_scale=-5.0,
        max_log_scale=0.0,
        min_sigma=0.005,
        max_sigma=0.10,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_components = n_components
        self.min_log_scale = min_log_scale
        self.max_log_scale = max_log_scale
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma

        self.gru = nn.GRU(1, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 3 * n_components)
        self.context_init = nn.Parameter(torch.zeros(hidden_dim))
        self.register_buffer("log_mean", torch.tensor(0.0))
        self.register_buffer("log_std", torch.tensor(1.0))

        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.zero_()
            if n_components > 1:
                self.head.bias[:n_components] = torch.linspace(-1.0, 1.0, n_components)

    def set_normalization(self, mean_log, std_log):
        self.log_mean.fill_(float(mean_log))
        self.log_std.fill_(float(std_log))

    def features(self, w):
        return ((torch.log(w.clamp_min(1e-4)) - self.log_mean) / self.log_std).unsqueeze(-1)

    def init_hidden(self, batch=1):
        return self.context_init.view(1, 1, -1).expand(1, batch, -1).contiguous()

    def params(self, h):
        """Mixture parameters (log-weights, mu, sigma) in log-seconds from a hidden state."""
        raw = self.head(h)
        K = self.n_components
        locs, log_scales, logits = raw[..., :K], raw[..., K : 2 * K], raw[..., 2 * K :]
        log_scales = clamp_preserve_gradients(log_scales, self.min_log_scale, self.max_log_scale)
        logpi = torch.log_softmax(logits, dim=-1)
        mu = self.log_mean + self.log_std * locs
        sigma = self.min_sigma + self.log_std * torch.exp(log_scales)
        sigma = clamp_preserve_gradients(sigma, self.min_sigma, self.max_sigma)
        return logpi, mu, sigma

    def step(self, h, w):
        """Advance the hidden state (1, B, H) by one interval per sequence (B,)."""
        _, h_new = self.gru(self.features(w.view(-1, 1)), h)
        return h_new

    def run(self, h0, ws):
        """Hidden states after each interval of ws (B, T)."""
        return self.gru(self.features(ws), h0)

    def seq_params(self, h0, ws):
        """Mixture parameters predicting each interval of ws from the intervals before it."""
        out, _ = self.run(h0, ws)
        context = torch.cat([h0[0].unsqueeze(1), out[:, :-1]], dim=1)
        return self.params(context)


class NTPPDetector:
    """Beat-by-beat detection and correction with online adaptation of the output head."""

    def __init__(
        self,
        model,
        device="cpu",
        eta_e=2.0,
        eta_s=0.0,
        eta_m=2.0,
        eta_t=2.5,
        eta_imp_e=8.75,
        eta_imp_s=3.85,
        eta_imp_m=6.5,
        eta_imp_t=20.0,
        Q_lookahead=3,
        lookback=True,
        online_learning=True,
        learning_rate=3e-4,
        weight_decay=1e-4,
        window_size=90.0,
        update_every=15,
        update_steps=3,
        pretrain_duration=300.0,
        pretrain_steps=300,
        pretrain_lr=2e-3,
        pretrain_val_frac=0.2,
        pretrain_patience=50,
        set_normalization=True,
        min_log_std=0.15,
        min_rr_interval=0.25,
        max_rr_interval=3.0,
        mad_threshold=4.0,
        min_mad_log=0.02,
        max_mad_log=0.04,
        max_mad_log_ceiling=0.08,
        adaptive_mad_k=1.5,
        burnin_median_win=31,
        pattern_delta=0.08,
        pattern_reach=3,
        max_fill_factor=3.0,
        fd_step=0.005,
        verbose=True,
    ):
        self.model = model.to(device)
        self.device = device

        self.eta = {
            "extra": eta_e,
            "missed": eta_s,
            "misplaced": eta_m,
            "two_misplaced": eta_t,
        }
        self.eta_imp = {
            "extra": eta_imp_e,
            "missed": eta_imp_s,
            "misplaced": eta_imp_m,
            "misplaced_prev": eta_imp_m,
            "two_misplaced": eta_imp_t,
        }
        self.Q = int(Q_lookahead)
        self.lookback = bool(lookback)

        self.online_learning = online_learning
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.window_size = window_size
        self.update_every = max(1, int(update_every))
        self.update_steps = int(update_steps)

        self.pretrain_duration = pretrain_duration
        self.pretrain_steps = int(pretrain_steps)
        self.pretrain_lr = pretrain_lr
        self.pretrain_val_frac = pretrain_val_frac
        self.pretrain_patience = pretrain_patience
        self.set_normalization = set_normalization
        self.min_log_std = min_log_std

        self.min_rr = float(min_rr_interval)
        self.max_rr = float(max_rr_interval)
        self.mad_threshold = mad_threshold
        self.min_mad_log = float(min_mad_log)
        self.max_mad_log = float(max_mad_log)
        self.max_mad_log_ceiling = float(max_mad_log_ceiling)
        self.adaptive_mad_k = float(adaptive_mad_k)
        self.mad_cap = self.max_mad_log
        self.burnin_median_win = int(burnin_median_win)
        self.pattern_delta = float(pattern_delta)
        self.pattern_reach = max(1, int(pattern_reach))

        self.max_fill_factor = max_fill_factor
        self.fd_step = fd_step
        self.verbose = verbose
        self.optimizer = self._make_online_optimizer()

    def _make_online_optimizer(self):
        return torch.optim.Adam(
            self.model.head.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

    def _t(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _log(self, msg):
        if self.verbose:
            print(msg)

    # Hidden-state cache

    def get_hidden(self, k):
        """Hidden state after beat k; intervals that span an unfilled gap are skipped."""
        if k < len(self.h_cache):
            return self.h_cache[k]
        with torch.no_grad():
            if not self.h_cache:
                self.h_cache.append(self.model.init_hidden())
            idx = range(len(self.h_cache), k + 1)
            feed = [i for i in idx if self.nodes[i].code != CODE_GAP]
            if feed:
                ws = self._t([self.u[i] - self.u[i - 1] for i in feed]).view(1, -1)
                out, _ = self.model.run(self.h_cache[-1], ws)
            h, j = self.h_cache[-1], 0
            for i in idx:
                if self.nodes[i].code != CODE_GAP:
                    h = out[:, j].unsqueeze(0)
                    j += 1
                self.h_cache.append(h)
        return self.h_cache[k]

    def invalidate_from(self, k):
        del self.h_cache[max(k, 1) :]

    # Burn-in and pretraining

    def _clip_mad(self, mad):
        return float(np.clip(mad, self.min_mad_log, self.mad_cap))

    def _premature_pattern(self, w):
        """Mask of intervals in a short-then-long (premature beat and pause) pattern."""
        d = self.pattern_delta
        n = len(w)
        mask = np.zeros(n, bool)
        if d <= 0 or n < 3:
            return mask
        lw = np.log(np.clip(np.asarray(w, dtype=float), 1e-3, None))
        ref = lw[0]
        j = 1
        while j < n - 1:
            if lw[j] < ref - d:
                stop = min(n - 1, j + self.pattern_reach)
                pause = next((q for q in range(j, stop) if lw[q + 1] - lw[j] > d), None)
                if pause is not None:
                    mask[j : pause + 2] = True
                    j = pause + 2
                    continue
            ref = lw[j]
            j += 1
        return mask

    def _burnin_stats(self, w):
        """Running median of log(w) and the unbounded MAD of the residuals, both computed
        outside premature-beat patterns."""
        lw = np.log(np.clip(np.asarray(w, dtype=float), 1e-3, None))
        win = self.burnin_median_win
        keep = ~self._premature_pattern(w)
        if keep.sum() < max(10, len(lw) // 4):
            keep = np.ones(len(lw), bool)
        if win > 1 and len(lw) >= win:
            idx = np.flatnonzero(keep)
            med = median_filter(lw[idx], size=min(win, len(idx)), mode="nearest")
            center = np.interp(np.arange(len(lw)), idx, med)
        else:
            center = np.full(len(lw), float(np.median(lw[keep])))
        mad = float(median_abs_deviation(lw[keep] - center[keep], scale="normal"))
        return center, mad

    def _set_mad_cap(self, end_time):
        """Bound the outlier band by the variability of the recording's own burn-in."""
        self.mad_cap = self.max_mad_log
        u = np.asarray(self.u)
        w = np.diff(u[: int(np.searchsorted(u, end_time, side="right"))])
        w = w[(w >= self.min_rr) & (w <= self.max_rr)]
        if self.adaptive_mad_k <= 0 or len(w) < 20:
            return
        _, mad = self._burnin_stats(w)
        ceiling = max(self.max_mad_log, self.max_mad_log_ceiling)
        self.mad_cap = float(np.clip(self.adaptive_mad_k * mad, self.max_mad_log, ceiling))

    def remove_burn_in_outliers(self, end_time):
        """Remove burn-in beats that split a normal interval into abnormally short ones."""
        removed = 0
        while True:
            end = int(np.searchsorted(np.asarray(self.u), end_time, side="right"))
            w = np.diff(np.asarray(self.u[:end]))
            if len(w) < 10:
                break
            center, mad = self._burnin_stats(w)
            thr = self.mad_threshold * self._clip_mad(mad)
            best = None
            for i in np.flatnonzero((np.log(w) < center - thr) | (w < self.min_rr)):
                options = []
                if i + 1 < len(w):
                    options.append((i + 1, w[i] + w[i + 1]))
                if i >= 1:
                    options.append((i, w[i - 1] + w[i]))
                for beat, merged in options:
                    dev = abs(np.log(merged) - center[i])
                    if dev <= thr and (best is None or dev < best[0]):
                        best = (dev, beat)
            if best is None:
                break
            beat = best[1]
            self.nodes[beat].code = CODE_PREPROC
            del self.nodes[beat]
            del self.u[beat]
            removed += 1
        return removed

    def pretrain(self):
        """Fit all weights to the normal intervals of the burn-in, with early stopping on its
        last part. Outlier intervals are imputed as inputs and never used as targets."""
        end_time = self.u[0] + self.pretrain_duration
        self._set_mad_cap(end_time)
        removed = self.remove_burn_in_outliers(end_time)

        u = np.asarray(self.u)
        end = max(int(np.searchsorted(u, end_time, side="right")), min(len(u), 60))
        w = np.diff(u[:end])
        if len(w) < 10:
            self._log("Burn-in: too few beats, pretraining skipped")
            return
        center, mad = self._burnin_stats(w)
        ok = (
            (np.abs(np.log(w) - center) <= self.mad_threshold * self._clip_mad(mad))
            & (w >= self.min_rr)
            & (w <= self.max_rr)
        )
        pattern = self._premature_pattern(w)
        if (ok & ~pattern).sum() >= max(10, len(w) // 4):
            ok &= ~pattern
        self._log(
            f"Burn-in: {len(w) + removed} intervals, {removed} beats removed, "
            f"{int((~ok).sum())} outlier intervals masked"
        )

        if self.set_normalization:
            log_clean = np.log(w[ok] if ok.sum() >= 5 else w)
            self.model.set_normalization(log_clean.mean(), max(log_clean.std(), self.min_log_std))
        if ok.sum() < 5 or self.pretrain_steps <= 0:
            self.optimizer = self._make_online_optimizer()
            return

        val_from = int((1.0 - self.pretrain_val_frac) * len(w))
        idx = np.arange(len(w))
        fill = np.clip(np.exp(center), self.min_rr, self.max_rr)
        X = self._t(np.where(ok, w, fill).astype(np.float32)[None, :])
        train = self._t((ok & (idx < val_from)).astype(np.float32)[None, :])
        val = self._t((ok & (idx >= val_from)).astype(np.float32)[None, :])
        if val.sum() < 5:
            val = train.clone()
        h0 = self.model.init_hidden()

        def nll(mask):
            ll = mix_logpdf(X, *self.model.seq_params(h0, X))
            return -(mask * ll).sum() / mask.sum().clamp_min(1e-8)

        opt = torch.optim.Adam(
            self.model.parameters(), lr=self.pretrain_lr, weight_decay=self.weight_decay
        )
        best, best_state, bad = float("inf"), None, 0
        for step in range(1, self.pretrain_steps + 1):
            self.model.train()
            opt.zero_grad()
            loss = nll(train)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                val_nll = float(nll(val))
            if val_nll < best - 1e-4:
                best, bad = val_nll, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.pretrain_patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self._log(f"Pretraining: stopped at step {step}, validation NLL {best:.3f}")
        self.optimizer = self._make_online_optimizer()

    # Online learning

    def update_online(self, k):
        """Refit the output head to the corrected intervals of the preceding window."""
        start = self.u[k] - self.window_size
        s = int(np.searchsorted(np.asarray(self.u[: k + 1]), start, side="left"))
        idx = [i for i in range(s + 1, k + 1) if self.nodes[i].code != CODE_GAP]
        if len(idx) < 10:
            return
        w = np.array([self.u[i] - self.u[i - 1] for i in idx])
        valid = np.array(
            [
                self.nodes[i].code not in _SYNTHETIC_CODES
                and self.nodes[i - 1].code not in _SYNTHETIC_CODES
                and self.min_rr <= wi <= self.max_rr
                for i, wi in zip(idx, w)
            ]
        )
        if valid.sum() >= 10:
            lw = np.log(w[valid])
            mad = self._clip_mad(float(median_abs_deviation(lw, scale="normal")))
            outlier = np.abs(lw - np.median(lw)) > self.mad_threshold * mad
            valid[np.flatnonzero(valid)[outlier]] = False
        if valid.sum() < 10:
            return

        weights = self._t(valid.astype(np.float32))
        ws = self._t(w).view(1, -1)
        h0 = self.get_hidden(s).detach()
        self.model.train()
        for _ in range(self.update_steps):
            self.model.zero_grad(set_to_none=True)
            ll = mix_logpdf(ws, *self.model.seq_params(h0, ws))[0]
            loss = -(weights * ll).sum() / weights.sum().clamp_min(1e-8)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.head.parameters(), 1.0)
            self.optimizer.step()
        self.model.zero_grad(set_to_none=True)
        self.invalidate_from(s + 1)

    # Hypothesis tests

    @torch.no_grad()
    def _expected_interval(self, h):
        logpi, mu, sigma = (t[0] for t in self.model.params(h[0]))
        m, _ = ln_moments(mu, sigma)
        return float((logpi.exp() * m).sum())

    @torch.no_grad()
    def sum_distributions(self, h_k, lp1, mu1, s1, need_three):
        """Lognormal mixtures for the sum of the next two and three intervals.

        The GRU is rolled forward along every path of mixture components. The variance of each
        sum includes the dependence between intervals, linearized by central finite
        differences, and each path is matched to a lognormal (Fenton-Wilkinson).
        """
        K, d = lp1.numel(), self.fd_step
        m1, v1 = ln_moments(mu1, s1)

        X1 = torch.cat([m1 - d, m1, m1 + d]).clamp_min(1e-3)
        H1 = self.model.step(h_k.expand(1, 3 * K, -1).contiguous(), X1)
        lp2, mu2, s2 = self.model.params(H1[0])
        m2, v2 = ln_moments(mu2, s2)
        m2_lo, m2_mid, m2_hi = m2[:K], m2[K : 2 * K], m2[2 * K :]
        v2_mid, lp2_mid = v2[K : 2 * K], lp2[K : 2 * K]
        theta = (m2_hi - m2_lo) / (2 * d)

        M2 = m1[:, None] + m2_mid
        V2 = (1 + theta) ** 2 * v1[:, None] + v2_mid
        mu_S2, s_S2 = fenton_wilkinson(M2, V2)
        S2 = ((lp1[:, None] + lp2_mid).reshape(-1), mu_S2.reshape(-1), s_S2.reshape(-1))
        if not need_three:
            return S2, None

        ii = torch.arange(K, device=self.device).repeat_interleave(K)
        x2 = m2_mid.reshape(-1)
        rows = torch.cat([K + ii, 2 * K + ii, ii, K + ii, K + ii])
        X2 = torch.cat([x2, x2, x2, x2 + d, x2 - d]).clamp_min(1e-3)
        H2 = self.model.step(H1[:, rows].contiguous(), X2)
        lp3, mu3, s3 = self.model.params(H2[0])
        m3, v3 = ln_moments(mu3, s3)
        n = K * K
        m3_mid, m3_w1hi, m3_w1lo, m3_w2hi, m3_w2lo = (
            m3[q * n : (q + 1) * n].view(K, K, K) for q in range(5)
        )
        v3_mid = v3[:n].view(K, K, K)
        lp3_mid = lp3[:n].view(K, K, K)
        a = (m3_w1hi - m3_w1lo) / (2 * d)
        b = (m3_w2hi - m3_w2lo) / (2 * d)
        c1 = 1 + theta[:, :, None] + a + b * theta[:, :, None]
        c2 = 1 + b
        M3 = m1[:, None, None] + m2_mid[:, :, None] + m3_mid
        V3 = c1**2 * v1[:, None, None] + c2**2 * v2_mid[:, :, None] + v3_mid
        mu_S3, s_S3 = fenton_wilkinson(M3, V3)
        lp_S3 = lp1[:, None, None] + lp2_mid[:, :, None] + lp3_mid
        return S2, (lp_S3.reshape(-1), mu_S3.reshape(-1), s_S3.reshape(-1))

    @torch.no_grad()
    def compute_scores(self, h_k, ws):
        """Log-likelihood of the upcoming intervals under each hypothesis."""
        P1 = tuple(t[0] for t in self.model.params(h_k[0]))
        S2, S3 = self.sum_distributions(h_k, *P1, need_three=len(ws) > 2)

        def ll(x, P):
            return float(mix_logpdf(self._t(x), *P))

        missing = -float("inf")
        return {
            "normal": ll(ws[0], P1),
            "missed": ll(ws[0], S2),
            "extra": ll(ws[0] + ws[1], P1) if len(ws) > 1 else missing,
            "misplaced": ll(ws[0] + ws[1], S2) if len(ws) > 1 else missing,
            "two_misplaced": ll(ws[0] + ws[1] + ws[2], S3) if len(ws) > 2 else missing,
        }

    def candidate_hypotheses(self, sc):
        """Hypotheses whose likelihood exceeds that of a normal beat by their threshold."""
        p, p_m, p_t = sc["normal"], sc["misplaced"], sc["two_misplaced"]
        out = [h for h in ("extra", "missed") if sc[h] > p + self.eta[h]]
        if p_m > p + self.eta["misplaced"]:
            if p_t > p_m + self.eta["two_misplaced"]:
                out.append("two_misplaced")
            out.append("misplaced")
        elif p_t > max(p, p_m) + self.eta["two_misplaced"]:
            out.append("two_misplaced")
        return out

    def _lookback_applies(self, k, h_k, ws, cands):
        """Whether moving the preceding beat u_k is also a candidate: a misplaced hypothesis
        holds, u_k is unmodified, and the interval after it is longer than expected."""
        if k < 1 or not {"misplaced", "two_misplaced"} & set(cands):
            return False
        if self.nodes[k].code != CODE_NORMAL or self.nodes[k - 1].code == CODE_GAP:
            return False
        if not self.min_rr <= self.u[k] - self.u[k - 1] <= self.max_rr:
            return False
        return ws[0] > self._expected_interval(h_k)

    # Corrections

    def _min_gap(self, span, parts):
        return min(self.min_rr, span / (2.0 * parts))

    def _lbfgs(self, objective, z0, max_iter=30):
        """Maximize objective(z) with L-BFGS. Returns (z, value)."""
        z = torch.tensor(z0, dtype=torch.float32, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS(
            [z],
            lr=1.0,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-7,
            tolerance_change=1e-10,
        )

        def closure():
            opt.zero_grad()
            with torch.enable_grad():
                loss = -objective(z)
                (z.grad,) = torch.autograd.grad(loss, z)
            return loss.detach()

        try:
            opt.step(closure)
        except RuntimeError:
            return z.detach(), -float("inf")
        with torch.no_grad():
            value = float(objective(z))
        return z.detach(), value

    @staticmethod
    def _top_seeds(scores, n):
        """Indices of the n best local maxima of a grid of scores."""
        sc = scores.cpu().numpy()
        last = len(sc) - 1
        peaks = [
            i
            for i in range(len(sc))
            if (i == 0 or sc[i] >= sc[i - 1])
            and (i == last or sc[i] >= sc[i + 1])
            and np.isfinite(sc[i])
        ]
        peaks.sort(key=lambda i: -sc[i])
        return peaks[:n] or [int(np.argmax(sc))]

    def optimize_single(self, h_k, span, coarse=96, n_seeds=3):
        """Offset of one beat within span that maximizes the joint likelihood of the two
        resulting intervals: grid search refined by L-BFGS."""
        with torch.no_grad():
            P1 = tuple(t[0] for t in self.model.params(h_k[0]))
        gap = self._min_gap(span, 2)
        lo, hi = gap, span - gap
        grid = np.linspace(lo, hi, coarse)
        with torch.no_grad():
            r = self._t(grid)
            H = self.model.step(h_k.expand(1, coarse, -1).contiguous(), r)
            P2 = self.model.params(H[0])
            scores = mix_logpdf(r, *P1) + mix_logpdf((span - r).clamp_min(1e-4), *P2)

        def objective(z):
            r = lo + (hi - lo) * torch.sigmoid(z)
            H = self.model.step(h_k, r.view(1))
            P2 = self.model.params(H[0])
            return (mix_logpdf(r, *P1) + mix_logpdf(span - r, *P2)).sum()

        best_r, best_v = float(grid[int(torch.argmax(scores))]), float(scores.max())
        for i in self._top_seeds(scores, n_seeds):
            f = np.clip((grid[i] - lo) / (hi - lo), 1e-4, 1 - 1e-4)
            z, v = self._lbfgs(objective, math.log(f / (1 - f)))
            if v > best_v:
                best_v, best_r = v, float(lo + (hi - lo) * torch.sigmoid(z))
        return best_r

    @torch.no_grad()
    def _two_scores(self, h_k, P1, span, r1, r2):
        r1, r2 = self._t(r1), self._t(r2)
        H1 = self.model.step(h_k.expand(1, r1.numel(), -1).contiguous(), r1)
        H2 = self.model.step(H1, r2)
        r3 = span - r1 - r2
        scores = (
            mix_logpdf(r1, *P1)
            + mix_logpdf(r2, *self.model.params(H1[0]))
            + mix_logpdf(r3.clamp_min(1e-4), *self.model.params(H2[0]))
        )
        return torch.where(r3 > 0, scores, torch.full_like(scores, -float("inf")))

    def optimize_two(self, h_k, span, coarse=30, n_seeds=3):
        """Offsets of two beats within span that maximize the joint likelihood of the three
        resulting intervals: grid search refined jointly by L-BFGS."""
        with torch.no_grad():
            P1 = tuple(t[0] for t in self.model.params(h_k[0]))
        gap = self._min_gap(span, 3)
        free = span - 3 * gap
        g = np.linspace(gap, span - 2 * gap, coarse)
        R1, R2 = np.meshgrid(g, g, indexing="ij")
        keep = (R1 + R2) <= span - gap
        R1, R2 = R1[keep], R2[keep]
        scores = self._two_scores(h_k, P1, span, R1, R2)

        def intervals(z):
            return gap + free * torch.softmax(torch.cat([z, z.new_zeros(1)]), dim=0)

        def objective(z):
            r = intervals(z)
            H1 = self.model.step(h_k, r[0:1])
            H2 = self.model.step(H1, r[1:2])
            return (
                mix_logpdf(r[0], *P1)
                + mix_logpdf(r[1], *self.model.params(H1[0]))
                + mix_logpdf(r[2], *self.model.params(H2[0]))
            ).sum()

        order = torch.argsort(scores, descending=True).tolist()
        best_v = float(scores[order[0]])
        best = (float(R1[order[0]]), float(R1[order[0]] + R2[order[0]]))
        for i in order[:n_seeds]:
            r3 = span - R1[i] - R2[i]
            f = np.clip(np.array([R1[i], R2[i], r3]) - gap, 1e-4 * free, None)
            z, v = self._lbfgs(objective, [math.log(f[0] / f[2]), math.log(f[1] / f[2])])
            if v > best_v:
                r = intervals(z).tolist()
                best_v, best = v, (r[0], r[0] + r[1])
        return best

    def propose(self, hyp, k, h_k, ws):
        """Correction for a hypothesis: (original intervals, corrected intervals, beat offsets).
        The intervals start at u_k, or at u_{k-1} for the look-back correction."""
        if hyp == "misplaced_prev":
            w0 = self.u[k] - self.u[k - 1]
            span = w0 + ws[0]
            r = self.optimize_single(self.get_hidden(k - 1), span)
            return [w0] + ws, [r, span - r] + ws[1:], (r,)
        if hyp == "extra":
            return ws, [ws[0] + ws[1]] + ws[2:], ()
        if hyp == "missed":
            if ws[0] > 2.5 * self._expected_interval(h_k):
                t1, t2 = self.optimize_two(h_k, ws[0])
                return ws, [t1, t2 - t1, ws[0] - t2] + ws[1:], (t1, t2)
            r = self.optimize_single(h_k, ws[0])
            return ws, [r, ws[0] - r] + ws[1:], (r,)
        if hyp == "misplaced":
            span = ws[0] + ws[1]
            r = self.optimize_single(h_k, span)
            return ws, [r, span - r] + ws[2:], (r,)
        span = ws[0] + ws[1] + ws[2]
        t1, t2 = self.optimize_two(h_k, span)
        return ws, [t1, t2 - t1, span - t2] + ws[3:], (t1, t2)

    @torch.no_grad()
    def improvement_margin(self, hyp, k, h_k, original, corrected):
        """Look-ahead likelihood gain of a correction minus its required margin.

        The look-back correction starts one interval earlier and is scored over Q + 1
        intervals, so that its margin is comparable with the others.
        """
        prev = hyp == "misplaced_prev"
        n = min(self.Q + prev, len(original), len(corrected))
        h = self.get_hidden(k - 1) if prev else h_k
        ws = self._t([original[:n], corrected[:n]])
        P = self.model.seq_params(h.expand(1, 2, -1).contiguous(), ws)
        ll = mix_logpdf(ws, *P).sum(-1)
        return float(ll[1] - ll[0]) - self.eta_imp[hyp]

    def apply(self, hyp, k, offsets):
        """Apply a correction and return the number of beats to advance."""
        if hyp == "misplaced_prev":
            self._move(k, self.u[k - 1] + offsets[0], CODE_MOVED)
            self.invalidate_from(k)
            return 1
        if hyp == "extra":
            self.nodes[k + 1].code = CODE_REMOVED
            del self.nodes[k + 1]
            del self.u[k + 1]
        elif hyp == "missed":
            for j, offset in enumerate(offsets, start=1):
                node = BeatNode(self.u[k] + offset, CODE_INSERTED)
                self.nodes.insert(k + j, node)
                self.u.insert(k + j, node.time)
                self.all_nodes.append(node)
        else:
            code = CODE_MOVED if hyp == "misplaced" else CODE_TWO_MOVED
            for j, offset in enumerate(offsets, start=1):
                self._move(k + j, self.u[k] + offset, code)
        self.invalidate_from(k + 1)
        return len(offsets)

    def _move(self, k, time, code):
        self.nodes[k].time = time
        self.nodes[k].code = code
        self.u[k] = time

    # Detection

    def _load_series(self, rpeaks):
        rpeaks = np.asarray(rpeaks, dtype=float)
        if rpeaks.ndim != 1 or not np.all(np.isfinite(rpeaks)):
            raise ValueError("rpeaks must be a one-dimensional series of finite beat times")
        rpeaks = np.unique(rpeaks)
        if len(rpeaks) > 1 and not self.min_rr <= np.median(np.diff(rpeaks)) <= self.max_rr:
            raise ValueError(
                f"the median RR interval is {np.median(np.diff(rpeaks)):.4g}; "
                "beat times must be in seconds"
            )
        self.u = [float(t) for t in rpeaks]
        self.nodes = [BeatNode(t) for t in self.u]
        self.all_nodes = list(self.nodes)
        self.h_cache = []

    def detect_and_correct(self, rpeaks):
        """Detect and correct errors in a series of beat times in seconds.

        Returns the first BeatNode of the time-ordered output (linked through .next) and a
        Counter of the correction codes. Removed beats stay in the output at their original
        time and must be dropped to obtain the corrected series.
        """
        t_start = time.perf_counter()
        self._load_series(rpeaks)
        n_beats = len(self.u)
        hours = (self.u[-1] - self.u[0]) / 3600.0 if self.u else 0.0

        if n_beats >= 3:
            self.pretrain()
        self.model.eval()

        k, since_update = 0, 0
        n_ahead = max(self.Q, 3) + 3
        while k < len(self.u) - 1:
            h_k = self.get_hidden(k)
            ws = [
                self.u[k + 1 + j] - self.u[k + j] for j in range(min(n_ahead, len(self.u) - 1 - k))
            ]

            if self.max_fill_factor > 0:
                limit = self.max_fill_factor * self._expected_interval(h_k)
                if ws[0] > limit:
                    if self.nodes[k + 1].code == CODE_NORMAL:
                        self.nodes[k + 1].code = CODE_GAP
                        self.invalidate_from(k + 1)
                    k += 1
                    since_update += 1
                    continue
                ws = ws[: next((j for j, w in enumerate(ws) if w > limit), len(ws))]

            cands = self.candidate_hypotheses(self.compute_scores(h_k, ws))
            if self.lookback and self._lookback_applies(k, h_k, ws, cands):
                cands.append("misplaced_prev")
            best = None
            for hyp in cands:
                original, corrected, offsets = self.propose(hyp, k, h_k, ws)
                margin = self.improvement_margin(hyp, k, h_k, original, corrected)
                if margin > 0 and (best is None or margin > best[0]):
                    best = (margin, hyp, offsets)
            step = self.apply(best[1], k, best[2]) if best else 1

            k += step
            since_update += max(step, 1)
            if self.online_learning and since_update >= self.update_every and k < len(self.u):
                self.update_online(k)
                self.model.eval()
                since_update = 0

        elapsed = time.perf_counter() - t_start
        self.timing = {
            "beats": n_beats,
            "hours": hours,
            "total_s": elapsed,
            "ms_per_beat": 1000.0 * elapsed / max(n_beats, 1),
        }

        ordered = sorted(self.all_nodes, key=lambda n: n.time)
        for a, b in zip(ordered[:-1], ordered[1:]):
            a.next, b.prev = b, a
        return (ordered[0] if ordered else None), Counter(n.code for n in ordered)


_OPTIONS = [
    ("eta_e", float, "first-stage threshold, extra beat"),
    ("eta_s", float, "first-stage threshold, missed beat"),
    ("eta_m", float, "first-stage threshold, misplaced beat"),
    ("eta_t", float, "first-stage threshold, two misplaced beats"),
    ("eta_imp_e", float, "look-ahead margin, extra beat"),
    ("eta_imp_s", float, "look-ahead margin, missed beat"),
    ("eta_imp_m", float, "look-ahead margin, misplaced beat"),
    ("eta_imp_t", float, "look-ahead margin, two misplaced beats"),
    ("Q_lookahead", int, "intervals used by the look-ahead check"),
    ("lookback", bool, "also try moving the preceding beat"),
    ("online_learning", bool, "adapt the output head during detection"),
    ("learning_rate", float, "online learning rate"),
    ("weight_decay", float, "weight decay"),
    ("window_size", float, "online training window (s)"),
    ("update_every", int, "beats between online updates"),
    ("update_steps", int, "Adam steps per online update"),
    ("pretrain_duration", float, "burn-in used for pretraining (s)"),
    ("pretrain_steps", int, "maximum pretraining steps"),
    ("pretrain_lr", float, "pretraining learning rate"),
    ("pretrain_patience", int, "early-stopping patience (steps)"),
    ("min_rr_interval", float, "shortest plausible RR interval (s)"),
    ("max_rr_interval", float, "longest plausible RR interval (s)"),
    ("mad_threshold", float, "outlier band, in units of the bounded log-MAD"),
    ("min_mad_log", float, "lower bound of the log-MAD"),
    ("max_mad_log", float, "smallest upper bound of the log-MAD"),
    ("max_mad_log_ceiling", float, "largest upper bound of the log-MAD"),
    ("adaptive_mad_k", float, "upper bound of the log-MAD, in units of its burn-in value"),
    ("burnin_median_win", int, "running-median window during burn-in (beats)"),
    ("pattern_delta", float, "log step that defines a short-then-long pattern"),
    ("pattern_reach", int, "intervals searched for the pause of such a pattern"),
    ("max_fill_factor", float, "leave gaps longer than this many expected intervals unfilled"),
    ("min_log_std", float, "lower bound of the input scale"),
    ("fd_step", float, "finite-difference step (s)"),
    ("hidden_dim", int, "GRU hidden units"),
    ("n_components", int, "mixture components"),
    ("min_sigma", float, "lower bound of the component scale"),
    ("max_sigma", float, "upper bound of the component scale"),
]


def _defaults():
    out = {}
    for cls in (MixtureOfLogNormalsGRU, NTPPDetector):
        for name, p in inspect.signature(cls.__init__).parameters.items():
            if p.default is not inspect.Parameter.empty:
                out[name] = p.default
    return out


def build_argparser():
    p = argparse.ArgumentParser(
        description="Detect and correct erroneous and ectopic heartbeats from R-peak times.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input_file", required=True, help="R-peak times in seconds, first column")
    p.add_argument("--labels_file", required=True, help="output: time (s) and code per beat")
    defaults = _defaults()
    for name, kind, text in _OPTIONS:
        if kind is bool:
            p.add_argument(
                f"--{name}",
                action=argparse.BooleanOptionalAction,
                default=defaults[name],
                help=text,
            )
        else:
            p.add_argument(f"--{name}", type=kind, default=defaults[name], help=text)
    p.add_argument("--load_model", default=None, help="initialize from a saved state_dict")
    p.add_argument("--save_model", default=None, help="save the final state_dict")
    p.add_argument("--seed", type=int, default=42, help="random seed for the initial weights")
    p.add_argument("--device", default="cpu", help="PyTorch device")
    return p


def build_detector(args):
    """Construct the model and detector from parsed command-line arguments."""
    torch.manual_seed(args.seed)

    def select(cls):
        names = inspect.signature(cls.__init__).parameters
        return {k: v for k, v in vars(args).items() if k in names}

    model = MixtureOfLogNormalsGRU(**select(MixtureOfLogNormalsGRU))
    if args.load_model:
        model.load_state_dict(torch.load(args.load_model, map_location=args.device))
    return NTPPDetector(model, set_normalization=args.load_model is None, **select(NTPPDetector))


def main():
    args = build_argparser().parse_args()
    rpeaks = np.loadtxt(args.input_file, ndmin=2)[:, 0]
    detector = build_detector(args)
    node, counts = detector.detect_and_correct(rpeaks)

    with open(args.labels_file, "w") as f:
        while node is not None:
            f.write(f"{node.time:.4f}\t{node.code}\n")
            node = node.next
    if args.save_model:
        torch.save(detector.model.state_dict(), args.save_model)

    t = detector.timing
    print(
        f"Processed {t['beats']} beats ({t['hours']:.2f} h) in {t['total_s']:.1f} s "
        f"({t['ms_per_beat']:.1f} ms/beat)"
    )
    for code, count in sorted(counts.items()):
        print(f"  {code:>2}  {CODE_NAMES[code]:<34}{count:>8}")
    print(f"Output written to {args.labels_file}")


if __name__ == "__main__":
    main()
