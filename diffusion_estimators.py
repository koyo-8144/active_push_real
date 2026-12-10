"""
ProPPush Diffusion estimators for real-robot deployment in active_proppush.

A ProPPush run (~/phypush_mujoco/proppush/train_diffusion.py) is CARD on top of a
FROZEN PhyPush Transformer:
  1. the Transformer (estimators.PhyPushEstimator, fed exactly as evaluate_real.py
     feeds it) gives a first (mass, mu) y_0_hat and a context: the encoder output
     averaged over its tokens and layer-normalized (+ the standardized cond token
     for *_cond variants trained with concat on);
  2. the diffusion network eps_theta turns noise into PROPPUSH_N_Z (100) samples of
     (mass, mu) around y_0_hat by 1000 reverse steps;
  3. point estimate = mean of the middle 95 % of the samples, 95 % interval =
     2.5th..97.5th percentile -- as proppush/evaluate_real_diffusion.py.

Everything is copied from the proppush code (diffusion_model.py, diffusion_utils.py
p_sample / p_sample_t_1to0, ema.py, guidance.py), so nothing from the training repo
is imported at runtime. Only the files of a run are read:
  results/diffusion/<tag>/<variant>/<LATEST>/config.json, ckpt.pth (or ckpt_best.pth)
  and the Transformer run it names (config.json "transformer_run"; if that path is
  from the training computer, the run of the same name under the PhyPush root here).

    from .diffusion_estimators import ProPPushEstimator
    est = ProPPushEstimator.from_variant("vel_manip_cond")
    out = est.estimate(window)      # m_est, mu_est, m_lo, m_hi, mu_lo, mu_hi, m_tf, ...
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .estimators import (PhyPushEstimator, find_run, Z_WARN, DEFAULT_CKPT_ROOT, START_MODE,
                         DEFAULT_GRIPPER)
from .consts import PHYPUSH_REPO, model_tag, PROPPUSH_CKPT, PROPPUSH_N_Z


def diff_root(gripper=None):
    """<PHYPUSH_REPO>/proppush/results/diffusion/<model_tag(START_MODE, gripper)>.
    PROPPUSH_CKPT_ROOT (closed) / PROPPUSH_CKPT_ROOT_OPENED (opened) override it."""
    gripper = gripper or DEFAULT_GRIPPER
    env = os.environ.get("PROPPUSH_CKPT_ROOT" + ("" if gripper == "closed" else "_OPENED"))
    return os.path.expanduser(env or os.path.join(
        PHYPUSH_REPO, "proppush", "results", "diffusion", model_tag(START_MODE, gripper)))


DEFAULT_DIFF_ROOT = diff_root()


# =============================================================================
# eps_theta  (proppush/diffusion_model.py, unchanged)
# =============================================================================
class ConditionalLinear(nn.Module):
    def __init__(self, num_in, num_out, n_steps):
        super().__init__()
        self.num_out = num_out
        self.lin = nn.Linear(num_in, num_out)
        self.embed = nn.Embedding(n_steps, num_out)
        self.embed.weight.data.uniform_()

    def forward(self, x, t):
        out = self.lin(x)
        gamma = self.embed(t)
        return gamma.view(-1, self.num_out) * out


class ConditionalGuidedModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n_steps = cfg['timesteps'] + 1
        self.cat_x = cfg['cat_x']
        self.cat_y_pred = cfg['cat_y_pred']
        data_dim = cfg['y_dim']
        if self.cat_x:
            data_dim += cfg['x_dim']
        if self.cat_y_pred:
            data_dim += cfg['y_dim']
        h = cfg['feature_dim']
        self.lin1 = ConditionalLinear(data_dim, h, n_steps)
        self.lin2 = ConditionalLinear(h, h, n_steps)
        self.lin3 = ConditionalLinear(h, h, n_steps)
        self.lin4 = nn.Linear(h, cfg['y_dim'])

    def forward(self, x, y_t, y_0_hat, t):
        parts = [y_t]
        if self.cat_y_pred:
            parts.append(y_0_hat)
        if self.cat_x:
            parts.append(x)
        e = torch.cat(parts, dim=1)
        e = F.softplus(self.lin1(e, t))
        e = F.softplus(self.lin2(e, t))
        e = F.softplus(self.lin3(e, t))
        return self.lin4(e)


# =============================================================================
# schedule and reverse sampling  (proppush/diffusion_utils.py + card_sampling.py)
# =============================================================================
def make_betas(cfg):
    T, a, b = cfg['timesteps'], cfg['beta_start'], cfg['beta_end']
    kind = cfg['beta_schedule']
    if kind == "linear":
        return torch.linspace(a, b, T)
    if kind == "quad":
        return torch.linspace(a ** 0.5, b ** 0.5, T) ** 2
    if kind == "const":
        return b * torch.ones(T)
    raise ValueError(f"beta_schedule {kind!r} is not supported here (linear / quad / const)")


class Schedule:
    def __init__(self, cfg, device):
        betas = make_betas(cfg).float().to(device)
        self.T = cfg['timesteps']
        self.alphas = 1.0 - betas
        self.one_minus_alphas_bar_sqrt = torch.sqrt(1 - self.alphas.cumprod(dim=0))


def _coef(v, t):
    return v[t].reshape(1, 1)


@torch.no_grad()
def p_sample(model, x, y, y_0_hat, y_T_mean, t, alphas, omab):
    """diffusion_utils.p_sample (one reverse step y_t -> y_{t-1})."""
    z = torch.randn_like(y)
    tt = torch.tensor([t], device=y.device)
    alpha_t = _coef(alphas, t)
    s_t, s_tm1 = _coef(omab, t), _coef(omab, t - 1)
    sab_t, sab_tm1 = (1 - s_t.square()).sqrt(), (1 - s_tm1.square()).sqrt()
    gamma_0 = (1 - alpha_t) * sab_tm1 / s_t.square()
    gamma_1 = s_tm1.square() * alpha_t.sqrt() / s_t.square()
    gamma_2 = 1 + (sab_t - 1) * (alpha_t.sqrt() + sab_tm1) / s_t.square()
    eps = model(x, y, y_0_hat, tt)
    y0 = 1 / sab_t * (y - (1 - sab_t) * y_T_mean - eps * s_t)
    mean = gamma_0 * y0 + gamma_1 * y + gamma_2 * y_T_mean
    beta_hat = s_tm1.square() / s_t.square() * (1 - alpha_t)
    return mean + beta_hat.sqrt() * z


@torch.no_grad()
def p_sample_t_1to0(model, x, y, y_0_hat, y_T_mean, omab):
    tt = torch.tensor([0], device=y.device)
    s = _coef(omab, 0)
    sab = (1 - s.square()).sqrt()
    eps = model(x, y, y_0_hat, tt)
    return 1 / sab * (y - (1 - sab) * y_T_mean - eps * s)


@torch.no_grad()
def sample(model, sched, x, y_0_hat):
    """y_T ~ N(y_0_hat, I) -> y_0, as card_sampling.sample (prior mean = y_0_hat)."""
    cur = torch.randn_like(y_0_hat) + y_0_hat
    for t in reversed(range(1, sched.T)):
        cur = p_sample(model, x, cur, y_0_hat, y_0_hat, t, sched.alphas,
                       sched.one_minus_alphas_bar_sqrt)
    return p_sample_t_1to0(model, x, cur, y_0_hat, y_0_hat, sched.one_minus_alphas_bar_sqrt)


def trimmed_mean(S, rng=(2.5, 97.5)):
    """card_sampling.trimmed_mean: S (N, n_z, K) -> (N, K)."""
    n = S.shape[1]
    s = np.sort(S, axis=1)
    lo, hi = int(rng[0] / 100 * n), int(rng[1] / 100 * n)
    if rng[0] == 50 and rng[1] == 50:
        return np.median(S, axis=1)
    return s[:, lo:hi].mean(axis=1)


# =============================================================================
# ONE ProPPush ESTIMATOR
# =============================================================================
def diffusion_run(variant, root=DEFAULT_DIFF_ROOT):
    return find_run(variant, root)


class ProPPushEstimator:
    """One trained ProPPush run: its frozen Transformer, eps_theta (EMA weights),
    the noise schedule and the y scaler."""
    backend = "diffusion"

    def __init__(self, run_dir, ckpt=PROPPUSH_CKPT, tf_root=DEFAULT_CKPT_ROOT, device=None,
                 n_z=PROPPUSH_N_Z, seed=0, gripper=None):
        self.run_dir = os.path.abspath(os.path.expanduser(run_dir))
        with open(os.path.join(self.run_dir, "config.json")) as f:
            self.cfg = cfg = json.load(f)
        self.variant = cfg['variant']
        self.n_z = int(n_z or cfg.get('n_z_samples', 100))
        self.seed = seed

        # --- the frozen Transformer this run was trained on ---
        trun = cfg['transformer_run']
        if not os.path.isdir(trun):             # path from the training computer
            local = os.path.join(os.path.expanduser(tf_root), self.variant, os.path.basename(trun))
            if not os.path.isdir(local):
                raise FileNotFoundError(
                    f"the Transformer run of this diffusion run, {os.path.basename(trun)}, "
                    f"is not under {os.path.join(tf_root, self.variant)} (copy that run too)")
            trun = local
        self.guide = PhyPushEstimator(trun, weights=cfg.get('transformer_weights', 'best'),
                                      device=device, gripper=gripper)  # checks mode + gripper
        self.gripper = self.guide.gripper
        if self.guide.variant != self.variant:
            raise ValueError(f"{trun} is a '{self.guide.variant}' run, not '{self.variant}'")
        mode = cfg.get('start_mode', self.guide.cfg.get('start_mode', 'approach'))
        if mode != START_MODE:
            raise ValueError(f"run trained on {mode} pushes, consts.START_MODE is {START_MODE}")
        self.device = self.guide.device
        self.real_columns = self.guide.real_columns
        self.trained_noise_sigma = float(cfg.get('vel_noise_sigma', 0.0) or 0.0)
        self.concat = bool(cfg.get('concat_cond_to_context', False)) and self.guide.cfg['cond_dim'] > 0
        self._h = None
        self.guide.model.transformer_encoder.register_forward_hook(self._catch)

        # --- eps_theta with the EMA weights (as evaluate_diffusion.load_run) ---
        self.model = ConditionalGuidedModel(cfg).to(self.device)
        path = os.path.join(self.run_dir, "ckpt.pth" if ckpt == "last" else f"ckpt_{ckpt}.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint not found: {path}")
        try:
            st = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:                      # torch older than 1.13
            st = torch.load(path, map_location=self.device)
        self.model.load_state_dict(st[0], strict=True)
        if cfg.get('ema', True) and len(st) > 4:
            shadow = st[-1]
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(shadow[name].to(self.device))
        self.model.eval()
        self.weights = path
        self.sched = Schedule(cfg, self.device)
        self.y_mean = np.asarray(cfg['y_scaler_mean'], np.float32).reshape(1, -1)
        self.y_scale = np.asarray(cfg['y_scaler_scale'], np.float32).reshape(1, -1)
        self.trim = tuple(cfg.get('trimmed_mean_range', (2.5, 97.5)))
        self.picp = tuple(cfg.get('PICP_range', (2.5, 97.5)))

    def _catch(self, _module, _inp, out):
        self._h = out

    @classmethod
    def from_variant(cls, variant, root=DEFAULT_DIFF_ROOT, **kw):
        return cls(diffusion_run(variant, root), **kw)

    def describe(self):
        return (f"[{self.variant} / ProPPush, gripper {self.gripper}] {self.weights}\n"
                f"    Transformer {self.guide.weights}\n"
                f"    {self.n_z} samples x {self.sched.T} reverse steps, context "
                f"{self.cfg['x_dim']} (concat cond {self.concat}), trained with velocity "
                f"noise {self.trained_noise_sigma:.6f} m/s (not injected at deployment)")

    @torch.no_grad()
    def estimate(self, window):
        """{'variant', 'backend', 'm_est', 'mu_est', 'm_lo', 'm_hi', 'mu_lo', 'mu_hi',
        'm_std', 'mu_std', 'm_tf', 'mu_tf', 'z', 'z_warn', 'samples'} for one push;
        samples = the (n_z, 2) draws of (mass, mu)."""
        x, cond, z = self.guide.build_input(window)
        xt = torch.from_numpy(x).to(self.device)
        ct = None if cond is None else torch.from_numpy(cond).to(self.device)
        preds, _, _ = self.guide.model(xt, cond=ct)
        ctx = self._h.mean(dim=1)
        ctx = F.layer_norm(ctx, ctx.shape[1:])
        if self.concat:
            ctx = torch.cat([ctx, ct.to(ctx.dtype)], dim=-1)
        tf = preds.cpu().numpy()
        h = torch.from_numpy(((tf - self.y_mean) / self.y_scale).astype(np.float32)).to(self.device)
        torch.manual_seed(self.seed)
        y0 = sample(self.model, self.sched, ctx.repeat_interleave(self.n_z, 0),
                    h.repeat_interleave(self.n_z, 0))
        S = y0.cpu().numpy() * self.y_scale + self.y_mean           # (n_z, 2)
        S = S[None]
        est = trimmed_mean(S, self.trim)[0]
        lo, hi = np.percentile(S[0], self.picp, axis=0)
        return {"variant": self.variant, "backend": self.backend,
                "m_est": float(est[0]), "mu_est": float(est[1]),
                "m_lo": float(lo[0]), "m_hi": float(hi[0]),
                "mu_lo": float(lo[1]), "mu_hi": float(hi[1]),
                "m_std": float(S[0, :, 0].std()), "mu_std": float(S[0, :, 1].std()),
                "m_tf": float(tf[0, 0]), "mu_tf": float(tf[0, 1]),
                "z": z, "z_warn": any(abs(v) > Z_WARN for v in z.values()),
                "samples": S[0].astype(np.float32)}
