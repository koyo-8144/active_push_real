"""
PhyPush Transformer estimators for real-robot deployment in active_proppush.

Loads the runs that ~/phypush_mujoco/phypush/train.py writes and turns one real
push's 60-step inference window into a (mass, mu) estimate, feeding every
channel exactly as that repo's evaluate_real.py does:

    input_vel        <- v_local_z            raw (never standardized)
    arm_manip_w      <- manipulability       \
    arm_dir_manip_w  <- dir_manipulability    |  log if the run's config says so,
    arm_lam_w        <- osim_lam              |  then standardized with the run's
    arm_meff_w       <- eff_mass             /   own stats.npz (training split)
    *_cond variants  <- the window MINIMUM of that channel, then standardized

START MODE. The checkpoint set follows consts.START_MODE (consts.MODEL_TAG):
approach -> the approach runs, contact -> the contact-start runs. A run whose
config.json says another start mode is refused, so an approach model is never fed
a contact window or the reverse. Every chosen variant is loaded as PhyPush
('<variant>') and / or ProPPush Diffusion on that same variant ('<variant>_diffusion',
diffusion_estimators.py): consts.ESTIMATOR_BACKENDS = both (default) | phypush | proppush.

The default runs are the NOISE-TRAINED set (checkpoints/<csv>__noisy/). Noise
was injected into the simulated velocity during training only, so that the
model would tolerate the real sensor noise. NOTHING IS INJECTED HERE: the real
v_local_z already carries that noise.

A run folder holds config.json, stats.npz and the weights; the model and its
standardization therefore always come from the same training run.

    from .estimators import load_estimators
    bank = load_estimators()                      # every variant under the root
    out = bank["vel_only"].estimate(window)       # window: {real column: (60,) array}
    out["m_est"], out["mu_est"]

The model class below is PhysicsTransformerEstimator from phypush/models.py,
copied unchanged, so this file needs nothing from the phypush folder at runtime.
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn

# The models are small: more CPU threads do not make them faster, and PyTorch's
# default (every core) competes with libfranka's communication with the robot.
# TORCH_THREADS overrides; 0 leaves PyTorch's default.
_TORCH_THREADS = int(os.environ.get("TORCH_THREADS", 2))
if _TORCH_THREADS > 0 and hasattr(torch, "set_num_threads"):
    torch.set_num_threads(_TORCH_THREADS)

# =============================================================================
# CONFIGURATION
# =============================================================================
# Root holding one folder per variant, each with a LATEST file naming its newest
# run (train.py writes both): <PHYPUSH_REPO>/phypush/results/checkpoints/<MODEL_TAG of
# the start mode>. Override with PHYPUSH_CKPT_ROOT.
try:
    from .consts import START_MODE, PHYPUSH_REPO, MODEL_TAG
except ImportError:            # an old consts.py: the approach runs, as before
    START_MODE, PHYPUSH_REPO = "approach", os.path.expanduser("~/phypush_mujoco")
    MODEL_TAG = {"approach": "data_cube_closed_gripper_multi_angle_mjx__noisy"}
try:
    from .consts import model_tag
except ImportError:            # consts.py from before 2026-12-10: no opened-gripper models
    def model_tag(mode=None, gripper="closed"):
        if gripper != "closed":
            raise KeyError("consts.py has no MODEL_TAG_OPENED / model_tag(): copy the "
                           "2026-12-10 consts.py additions for the opened-gripper models")
        return MODEL_TAG[mode or START_MODE]
try:
    from .consts import GRIPPER_MODE
except ImportError:
    GRIPPER_MODE = "closed"

# The gripper state whose models load by default: GRIPPER_MODE, or closed for "both"
# (collect_estimate.py then loads the opened set as well, load_estimators(gripper=...)).
DEFAULT_GRIPPER = "opened" if GRIPPER_MODE == "opened" else "closed"


def ckpt_root(gripper=None):
    """<PHYPUSH_REPO>/phypush/results/checkpoints/<model_tag(START_MODE, gripper)>.
    PHYPUSH_CKPT_ROOT (closed) / PHYPUSH_CKPT_ROOT_OPENED (opened) override it."""
    gripper = gripper or DEFAULT_GRIPPER
    env = os.environ.get("PHYPUSH_CKPT_ROOT" + ("" if gripper == "closed" else "_OPENED"))
    return os.path.expanduser(env or os.path.join(
        PHYPUSH_REPO, "phypush", "results", "checkpoints", model_tag(START_MODE, gripper)))


DEFAULT_CKPT_ROOT = ckpt_root()

# Weights inside a run folder: best | last | epoch<N> | an explicit path.
# "best" is what evaluate.py / evaluate_real.py use by default.
DEFAULT_WEIGHTS = os.environ.get("PHYPUSH_WEIGHTS", "best")

# The seven variants that use velocity, in the order the eval tables list them.
ALL_VEL_VARIANTS = ("vel_only", "vel_manip_cond", "vel_dirmanip_cond",
                    "vel_manip_seq", "vel_dirmanip_seq", "vel_osim_seq",
                    "vel_eff_seq")

# Which ones load by default: consts.ESTIMATOR_VARIANTS. The ESTIMATOR_VARIANTS
# environment variable, when set, overrides it for one run.
BACKENDS = ("both", "phypush", "proppush")
try:
    from .consts import ESTIMATOR_BACKENDS as _CONST_BACKENDS
except ImportError:
    _CONST_BACKENDS = "phypush"
ESTIMATOR_BACKENDS = (os.environ.get("ESTIMATOR_BACKENDS", "").strip().lower()
                      or str(_CONST_BACKENDS).strip().lower())
if ESTIMATOR_BACKENDS not in BACKENDS:
    raise ValueError(f"ESTIMATOR_BACKENDS must be one of {BACKENDS}, got {ESTIMATOR_BACKENDS!r}")
try:
    from .consts import ESTIMATOR_VARIANTS as _CONST_VARIANTS
    DEFAULT_VARIANTS = tuple(_CONST_VARIANTS)
    VARIANTS_SOURCE = "consts.ESTIMATOR_VARIANTS"
except ImportError:            # imported outside the package, or an old consts.py
    DEFAULT_VARIANTS = ALL_VEL_VARIANTS
    VARIANTS_SOURCE = "estimators.ALL_VEL_VARIANTS"

VEL_PREFIX = "input_vel"

# Training channel -> column written by collect_multi_angle_data.py.
# Same table as phypush/configs.REAL_CHANNEL_COLUMN.
REAL_CHANNEL_COLUMN = {
    VEL_PREFIX:          "v_local_z",
    "arm_manip_w":       "manipulability",
    "arm_dir_manip_w":   "dir_manipulability",
    "arm_lam_w":         "osim_lam",
    "arm_meff_w":        "eff_mass",
    "arm_lam_noarm_w":   None,          # simulation only
    "arm_meff_noarm_w":  None,
}

# |z| beyond this means a real arm channel sits outside what training covered.
Z_WARN = 3.0


# =============================================================================
# MODEL  (phypush/models.py, unchanged)
# =============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class PhysicsTransformerEstimator(nn.Module):
    """Sequence -> (mass, mu) estimator. See phypush/models.py for the notes on
    the static conditioning token (cond_dim)."""
    def __init__(
        self,
        input_dim=1,
        d_model=64,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=128,
        seq_len=60,
        dropout=0.1,
        sharpness=10.0,
        cross_sharpness=10.0,
        m_sharpness=30.0,
        mu_sharpness=10.0,
        version=1,
        max_mass_scale=3.0,
        max_mu_scale=1.0,
        cond_dim=0,
    ):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.sharpness = sharpness
        self.cross_sharpness = cross_sharpness
        self.m_sharpness = m_sharpness
        self.mu_sharpness = mu_sharpness
        self.version = version
        self.max_mass_scale = max_mass_scale
        self.max_mu_scale = max_mu_scale
        self.input_dim = input_dim
        self.cond_dim = cond_dim

        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 10)

        # --- Static conditioning branch ---
        if self.cond_dim > 0:
            self.cond_proj = nn.Sequential(
                nn.Linear(cond_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.cond_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True, dropout=dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        if not self.version in [3, 4, 5, 6, 7, 8]:
            self.time_queries = nn.Parameter(torch.randn(1, seq_len, d_model))
            self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
            self.norm_dec = nn.LayerNorm(d_model)
            self.ffn_dec = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.ReLU(),
                nn.Linear(dim_feedforward, d_model)
            )
            self.norm_ffn = nn.LayerNorm(d_model)

        self.net_force_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )
        self.fric_force_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )

        if self.version in [1, 2, 3, 4, 5, 6, 7, 8]:
            self.phys_net_proj = nn.Linear(d_model, 1)
            self.phys_fric_proj = nn.Linear(d_model, 1)
        elif self.version == 2.5:
            self.phys_net_proj = nn.Linear(d_model * 2, 1)
            self.phys_fric_proj = nn.Linear(d_model * 2, 1)

        # MASS ESTIMATION
        if self.version in [1, 3, 4, 6]:
            self.q_mass = nn.Parameter(torch.randn(1, 1, d_model))
            self.mass_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mass_pred_mlp = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1), nn.Softplus())
        elif self.version in [2, 2.5]:
            self.q_mass = nn.Parameter(torch.randn(1, 1, d_model * 2))
            self.mass_attn = nn.MultiheadAttention(d_model * 2, 1, batch_first=True)
            self.mass_pred_mlp = nn.Sequential(nn.Linear(d_model * 2, 64), nn.ReLU(), nn.Linear(64, 1), nn.Softplus())
        elif self.version == 5:
            self.q_mass = nn.Parameter(torch.randn(1, 1, d_model))
            self.mass_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mass_pred_mlp = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1), nn.Softplus())
        elif self.version == 7:
            self.q_mass = nn.Parameter(torch.randn(1, 1, d_model))
            self.mass_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mass_pred_mlp = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1), nn.Softplus())
        elif self.version == 8:
            self.q_mass = nn.Parameter(torch.randn(1, 1, d_model))
            self.mass_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mass_pred_mlp = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1), nn.Sigmoid())
            nn.init.constant_(self.mass_pred_mlp[2].bias, -1.6)

        # FRICTION ESTIMATION
        if self.version in [1, 3]:
            self.q_fric = nn.Parameter(torch.randn(1, 1, d_model))
            self.fric_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mu_pred_mlp = nn.Sequential(nn.Linear(d_model + 1, 64), nn.ReLU(), nn.Linear(64, 1), nn.Softplus())
        elif self.version in [2, 2.5]:
            self.q_fric = nn.Parameter(torch.randn(1, 1, d_model * 2))
            self.fric_attn = nn.MultiheadAttention(d_model * 2, 1, batch_first=True)
            self.mu_pred_mlp = nn.Sequential(nn.Linear(d_model * 2 + 1, 64), nn.ReLU(), nn.Linear(64, 1), nn.Softplus())
        elif self.version == 4:
            self.q_fric = nn.Parameter(torch.randn(1, 1, d_model))
            self.fric_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mu_pred_mlp = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1), nn.Softplus())
        elif self.version == 5:
            self.q_fric = nn.Parameter(torch.randn(1, 1, d_model))
            self.fric_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mu_pred_mlp = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1), nn.Sigmoid())
        elif self.version in [6, 7]:
            self.q_fric = nn.Parameter(torch.randn(1, 1, d_model))
            self.fric_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mu_pred_mlp = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
        elif self.version == 8:
            self.q_fric = nn.Parameter(torch.randn(1, 1, d_model))
            self.fric_attn = nn.MultiheadAttention(d_model, 1, batch_first=True)
            self.mu_pred_mlp = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1), nn.Sigmoid())
            nn.init.constant_(self.mu_pred_mlp[2].bias, -0.85)

    def forward(self, extracted_vel, cond=None):
        if len(extracted_vel.shape) == 2:
            x = extracted_vel.unsqueeze(-1)
        else:
            x = extracted_vel

        B, T, C = x.shape

        if C != self.input_dim:
            raise ValueError(
                f"Model built with input_dim={self.input_dim} but received "
                f"{C} channels."
            )

        z = self.input_proj(x)

        if self.version in [5, 8]:
            z = z * math.sqrt(self.d_model)
        else:
            z = self.input_norm(z)
            z = z * math.sqrt(self.d_model)

        z = self.pos_encoder(z)

        if self.cond_dim > 0:
            if cond is None:
                raise ValueError(
                    "Model was built with cond_dim>0 but forward() received "
                    "cond=None. Pass the static feature tensor, or rebuild with "
                    "cond_dim=0."
                )
            cond_tok = self.cond_norm(self.cond_proj(cond)).unsqueeze(1)  # (B, 1, d)
            z = torch.cat([cond_tok, z], dim=1)                           # (B, T+1, d)

        h_enc = self.transformer_encoder(z)

        if not self.version in [3, 4, 5, 6, 7, 8]:
            q_dec = self.time_queries.expand(B, -1, -1)
            attn_output, cross_weights_raw = self.cross_attn(
                query=q_dec*self.cross_sharpness,
                key=h_enc,
                value=h_enc,
                average_attn_weights=False
            )
            cross_weights = cross_weights_raw / (cross_weights_raw.sum(dim=-1, keepdim=True) + 1e-10)
            h_dec = self.norm_dec(q_dec + attn_output)
            h_dec = self.norm_ffn(h_dec + self.ffn_dec(h_dec))

        if self.version in [3, 4, 5, 6, 7, 8]:
            feat_net = self.net_force_mlp(h_enc)
            feat_fric = self.fric_force_mlp(h_enc)
        else:
            feat_net = self.net_force_mlp(h_dec)
            feat_fric = self.fric_force_mlp(h_dec)

        if self.version in [2, 2.5]:
            h_enc_time = h_enc[:, 1:, :] if self.cond_dim > 0 else h_enc
            feat_net_enriched = torch.cat([feat_net, h_enc_time], dim=-1)
            feat_fric_enriched = torch.cat([feat_fric, h_enc_time], dim=-1)

        if self.version in [1, 2, 3, 4, 5, 6, 7, 8]:
            phys_net = self.phys_net_proj(feat_net)
            phys_fric = self.phys_fric_proj(feat_fric)
            phys_net = torch.abs(phys_net)
            phys_fric = torch.abs(phys_fric)
        elif self.version == 2.5:
            phys_net = self.phys_net_proj(feat_net_enriched)
            phys_fric = self.phys_fric_proj(feat_fric_enriched)
            phys_net = torch.abs(phys_net)
            phys_fric = torch.abs(phys_fric)

        if self.cond_dim > 0 and self.version in [3, 4, 5, 6, 7, 8]:
            phys_net = phys_net[:, 1:, :]
            phys_fric = phys_fric[:, 1:, :]
        assert phys_net.shape[1] == T, (
            f"phys_net has {phys_net.shape[1]} steps but the input had {T}. "
            f"The condition token was not stripped; PINN residuals would be "
            f"compared against misaligned timesteps.")

        q_m_batch = self.q_mass.expand(B, -1, -1)
        if self.version in [1, 3, 4, 5, 6, 7, 8]:
            mass_ctx, mass_weights = self.mass_attn(query=q_m_batch*self.m_sharpness, key=feat_net, value=feat_net)
        elif self.version in [2, 2.5]:
            mass_ctx, mass_weights = self.mass_attn(query=q_m_batch*self.m_sharpness, key=feat_net_enriched, value=feat_net_enriched)

        raw_mass_pred = self.mass_pred_mlp(mass_ctx.squeeze(1))
        mass_pred = raw_mass_pred * self.max_mass_scale

        q_f_batch = self.q_fric.expand(B, -1, -1)
        if self.version in [1, 3, 4, 5, 6, 7, 8]:
            fric_ctx, fric_weights = self.fric_attn(query=q_f_batch*self.mu_sharpness, key=feat_fric, value=feat_fric)
        elif self.version in [2, 2.5]:
            fric_ctx, fric_weights = self.fric_attn(query=q_f_batch*self.mu_sharpness, key=feat_fric_enriched, value=feat_fric_enriched)

        if self.version in [4, 5, 6, 7, 8]:
            fric_input = torch.cat([fric_ctx.squeeze(1)], dim=-1)
        else:
            fric_input = torch.cat([fric_ctx.squeeze(1), mass_pred], dim=-1)

        raw_mu_pred = self.mu_pred_mlp(fric_input)
        mu_pred = raw_mu_pred * self.max_mu_scale

        preds = torch.cat([mass_pred, mu_pred], dim=-1)

        if self.version in [3, 4, 5, 6, 7, 8]:
            return preds, (None, mass_weights, fric_weights), (phys_net, phys_fric)
        else:
            return preds, (cross_weights, mass_weights, fric_weights), (phys_net, phys_fric)


# =============================================================================
# RUN FOLDERS AND STANDARDIZATION  (phypush/dataset.py + evaluate.py logic)
# =============================================================================
def find_run(variant, root=DEFAULT_CKPT_ROOT):
    """<root>/<variant>/<newest run>, as named by that variant's LATEST file."""
    vdir = os.path.join(os.path.expanduser(root), variant)
    latest = os.path.join(vdir, "LATEST")
    if os.path.exists(latest):
        with open(latest) as f:
            run = os.path.join(vdir, f.read().strip())
        if os.path.isdir(run):
            return run
        raise FileNotFoundError(f"{latest} names {run}, which does not exist")
    if not os.path.isdir(vdir):
        raise FileNotFoundError(f"no folder for variant '{variant}' under {root}")
    runs = sorted(d for d in os.listdir(vdir) if os.path.isdir(os.path.join(vdir, d)))
    if len(runs) == 1:
        return os.path.join(vdir, runs[0])
    raise FileNotFoundError(f"{vdir} has no LATEST and {len(runs)} run folders; "
                            f"pass the run folder explicitly")


def weights_path(run, which=DEFAULT_WEIGHTS):
    """Same naming as phypush/evaluate.weights_path."""
    if which in ("best", "last"):
        return os.path.join(run, f"{which}_model.pth")
    if which.startswith("epoch"):
        return os.path.join(run, f"transformer_{which}.pth")
    return which


def load_stats(path, cfg):
    """stats.npz as phypush/dataset.save_stats wrote it, or None (vel_only).

    The numeric fields load without pickle. The channel names are an object
    array, which can fail to unpickle when the robot computer runs an older
    numpy than the training computer; they are only a cross-check here (the
    run's config.json already fixes the channel order), so that failure is a
    warning rather than an error.
    """
    d = np.load(path, allow_pickle=True)
    if str(d["kind"]) == "none":
        return None
    stats = dict(mean=np.asarray(d["mean"], np.float32),
                 std=np.asarray(d["std"], np.float32),
                 kind=str(d["kind"]),
                 log=[bool(x) for x in np.atleast_1d(d["log"])],
                 variant=str(d["variant"]) if "variant" in d else None,
                 channels=list(cfg["stats_channels"]))
    try:
        stats["channels"] = [str(c) for c in np.atleast_1d(d["channels"]).tolist()]
    except Exception as exc:                                # noqa: BLE001
        print(f"  [WARNING] could not read the channel names in {path} "
              f"({type(exc).__name__}); using config.json's order instead.")

    if stats["channels"] != list(cfg["stats_channels"]) or \
            stats["log"] != [bool(x) for x in cfg["stats_log"]]:
        raise ValueError(f"{path} was saved for channels {stats['channels']} "
                         f"(log {stats['log']}) but config.json says "
                         f"{cfg['stats_channels']} (log {cfg['stats_log']}).")
    K = len(stats["channels"])
    if stats["mean"].size != K or stats["std"].size != K:
        raise ValueError(f"{path} holds {stats['mean'].size} mean(s) for {K} channel(s)")
    if not np.all(stats["std"] > 0):
        raise ValueError(f"non-positive std in {path}: {stats['std'].ravel().tolist()}")
    return stats


def apply_stats(feat, stats):
    """phypush/dataset.apply_stats: cond (N,K) or seq (N,T,K)."""
    if feat.ndim == 2:
        return ((feat - stats["mean"]) / stats["std"]).astype(np.float32)
    return ((feat - stats["mean"][None]) / stats["std"][None]).astype(np.float32)


def real_channel(window, prefix, log):
    """One arm channel from the real window, after the training transform.

    Returns (values (T,), None) or (None, reason). Same rules as
    phypush/evaluate.real_channel: a log channel needs every step finite and > 0.
    """
    col = REAL_CHANNEL_COLUMN.get(prefix)
    if col is None:
        return None, f"'{prefix}' is not logged on the real robot"
    if col not in window:
        return None, f"no '{col}' in the window"
    W = np.asarray(window[col], np.float64)
    if not np.isfinite(W).all():
        return None, f"'{col}' has non-finite steps"
    if log:
        if not (W > 0).all():
            return None, f"'{col}' has steps <= 0, cannot take the log"
        W = np.log(W)
    return W, None


# =============================================================================
# ONE ESTIMATOR
# =============================================================================
class PhyPushEstimator:
    """One trained run: its config, its standardization, its weights."""
    backend = "transformer"

    def __init__(self, run_dir, weights=DEFAULT_WEIGHTS, device=None, gripper=None):
        self.run_dir = os.path.abspath(os.path.expanduser(run_dir))
        with open(os.path.join(self.run_dir, "config.json")) as f:
            self.cfg = json.load(f)
        cfg = self.cfg
        self.start_mode = cfg.get("start_mode", "approach")   # runs before the modes
        if self.start_mode != START_MODE:
            raise ValueError(f"run trained on {self.start_mode} pushes, consts.START_MODE "
                             f"is {START_MODE}: {self.run_dir}")
        self.gripper = cfg.get("gripper", "closed")           # runs before 2026-12-10
        if gripper and self.gripper != gripper:
            raise ValueError(f"run trained on {self.gripper}-gripper pushes, {gripper} "
                             f"wanted: {self.run_dir}")
        self.variant = cfg["input_variant"]
        self.seq_len = int(cfg["seq_len"])
        self.trained_noise_sigma = float(cfg.get("vel_noise_sigma", 0.0) or 0.0)

        need = list(cfg["variant_seq_prefixes"]) + (
            [cfg["variant_cond_prefix"]] if cfg["variant_cond_prefix"] else [])
        unlogged = [p for p in need if REAL_CHANNEL_COLUMN.get(p) is None]
        if unlogged:
            raise ValueError(f"'{self.variant}' needs {unlogged}, which the real "
                             f"robot does not log")
        self.real_columns = ["v_local_z"] * bool(cfg["use_vel"]) + \
            [REAL_CHANNEL_COLUMN[p] for p in need]

        self.stats = load_stats(os.path.join(self.run_dir, "stats.npz"), cfg)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available()
                                              else "cpu"))
        self.weights = weights_path(self.run_dir, weights)
        if not os.path.exists(self.weights):
            raise FileNotFoundError(f"weights not found: {self.weights}")
        # Built exactly as phypush/evaluate.build_model.
        self.model = PhysicsTransformerEstimator(
            input_dim=cfg["input_dim"], d_model=cfg["d_model"], nhead=4,
            num_encoder_layers=cfg["num_enc"], seq_len=self.seq_len,
            dropout=cfg["dropout"], sharpness=cfg["sharpness"],
            cross_sharpness=cfg["cross_sharpness"], m_sharpness=cfg["m_sharpness"],
            mu_sharpness=cfg["mu_sharpness"], version=cfg["transformer_ver"],
            max_mass_scale=cfg["last_layer_ms"], max_mu_scale=cfg["last_layer_mus"],
            cond_dim=cfg["cond_dim"]).to(self.device)
        self.model.load_state_dict(torch.load(self.weights, map_location=self.device))
        self.model.eval()

    @classmethod
    def from_variant(cls, variant, root=DEFAULT_CKPT_ROOT, weights=DEFAULT_WEIGHTS,
                     device=None, gripper=None):
        return cls(find_run(variant, root), weights=weights, device=device, gripper=gripper)

    def describe(self):
        noise = (f"trained with velocity noise sigma {self.trained_noise_sigma:.6f} m/s "
                 f"(not injected at deployment)" if self.trained_noise_sigma > 0
                 else "trained without velocity noise")
        lines = [f"[{self.variant} / PhyPush, {self.start_mode}, gripper {self.gripper}] "
                 f"{self.weights}",
                 f"    inputs {self.real_columns}, cond_dim {self.cfg['cond_dim']}, "
                 f"seq_len {self.seq_len}, {noise}"]
        if self.stats is not None:
            for k, ch in enumerate(self.stats["channels"]):
                lines.append(f"    {ch:<16} mean {float(self.stats['mean'].ravel()[k]):.6f}  "
                             f"std {float(self.stats['std'].ravel()[k]):.6f}  "
                             f"log {self.stats['log'][k]}")
        return "\n".join(lines)

    def build_input(self, window):
        """(x (1,T,C), cond (1,K) or None, z (dict channel -> mean z)) as numpy.

        window maps real column names to the 60 inference-window values, e.g.
        process_and_save_data's result["window"], or the is_inference_region rows
        of a *_100steps.csv.
        """
        cfg = self.cfg
        T = self.seq_len
        for col in self.real_columns:
            if col not in window:
                raise ValueError(f"window has no '{col}'")
            if len(window[col]) != T:
                raise ValueError(f"'{col}' has {len(window[col])} steps, the model "
                                 f"needs {T}")

        vel = np.asarray(window["v_local_z"], np.float32)[None, :, None]   # (1,T,1)
        if not np.isfinite(vel).all():
            raise ValueError("'v_local_z' has non-finite steps")

        std_feat = None
        if cfg["cond_dim"]:
            W, why = real_channel(window, cfg["variant_cond_prefix"],
                                  cfg["variant_cond_log"])
            if W is None:
                raise ValueError(why)
            std_feat = apply_stats(np.array([[W.min()]], np.float32), self.stats)
        elif cfg["variant_seq_prefixes"]:
            chans = []
            for p, lg in zip(cfg["variant_seq_prefixes"], cfg["variant_seq_log"]):
                W, why = real_channel(window, p, lg)
                if W is None:
                    raise ValueError(why)
                chans.append(W)
            std_feat = apply_stats(np.stack(chans, -1)[None].astype(np.float32),
                                   self.stats)

        # phypush/evaluate.model_input
        seq = std_feat if (std_feat is not None and std_feat.ndim == 3) else None
        cond = std_feat if (std_feat is not None and std_feat.ndim == 2) else None
        if cfg["use_vel"]:
            x = vel if seq is None else np.concatenate([vel, seq], axis=-1)
        else:
            x = seq

        z = {}
        if std_feat is not None:
            zz = std_feat.reshape(-1, std_feat.shape[-1])
            for k, ch in enumerate(self.stats["channels"]):
                z[ch] = float(zz[:, k].mean())
        return (x.astype(np.float32),
                None if cond is None else cond.astype(np.float32), z)

    @torch.no_grad()
    def estimate(self, window):
        """{'variant', 'm_est', 'mu_est', 'z', 'z_warn'} for one push."""
        x, cond, z = self.build_input(window)
        xt = torch.from_numpy(x).to(self.device)
        ct = None if cond is None else torch.from_numpy(cond).to(self.device)
        preds, _, _ = self.model(xt, cond=ct)
        return {"variant": self.variant, "backend": self.backend,
                "m_est": float(preds[0, 0]), "mu_est": float(preds[0, 1]),
                "z": z, "z_warn": any(abs(v) > Z_WARN for v in z.values())}


# =============================================================================
# SEVERAL ESTIMATORS
# =============================================================================
def load_estimators(variants=None, root=None, weights=DEFAULT_WEIGHTS,
                    device=None, verbose=True, backends=None, gripper=None):
    """{key: estimator} for every variant that loads: '<variant>' for PhyPush,
    '<variant>_diffusion' for ProPPush.

    variants None -> the ESTIMATOR_VARIANTS env var if set, else
    consts.ESTIMATOR_VARIANTS. backends None -> the ESTIMATOR_BACKENDS env var if set,
    else consts.ESTIMATOR_BACKENDS: both | phypush | proppush.
    A variant that fails to load is reported and left out, so one missing run
    does not stop the others.
    gripper None -> DEFAULT_GRIPPER (GRIPPER_MODE; closed for "both"): the checkpoint
    set of that gripper state; every loaded run must have been trained on it.
    """
    gripper = gripper or DEFAULT_GRIPPER
    root = root or ckpt_root(gripper)
    source = "argument"
    if variants is None:
        env = os.environ.get("ESTIMATOR_VARIANTS", "").split()
        variants = env or list(DEFAULT_VARIANTS)
        source = "ESTIMATOR_VARIANTS env" if env else VARIANTS_SOURCE
    bank = {}
    if verbose:
        print(f"[estimators] start mode: {START_MODE}, gripper {gripper}")
        print(f"[estimators] variants: {list(variants)}  (from {source})")
        print(f"[estimators] backends: {backends or ESTIMATOR_BACKENDS}")
        print(f"[estimators] root    : {root}")
        print(f"[estimators] weights : {weights}")
    backends = (backends or ESTIMATOR_BACKENDS).strip().lower()
    if backends not in BACKENDS:
        raise ValueError(f"backends must be one of {BACKENDS}, got {backends!r}")
    want = []
    if backends in ("both", "phypush"):
        for v in variants:
            want.append(v)
            try:
                est = PhyPushEstimator.from_variant(v, root=root, weights=weights,
                                                    device=device, gripper=gripper)
            except Exception as exc:                        # noqa: BLE001
                print(f"[estimators] [skip] {v}: {type(exc).__name__}: {exc}")
                continue
            if est.variant != v:
                print(f"[estimators] [skip] {v}: its config.json says "
                      f"input_variant='{est.variant}'")
                continue
            bank[v] = est
            if verbose:
                print(est.describe())
    prop_ok = backends in ("both", "proppush")
    if prop_ok:
        try:
            from .diffusion_estimators import ProPPushEstimator, diff_root
        except Exception as exc:                            # noqa: BLE001
            print(f"[estimators] [skip] every ProPPush variant: diffusion_estimators.py "
                  f"failed to import ({type(exc).__name__}: {exc})")
            want += [f"{v}_diffusion" for v in variants]
            prop_ok = False
    if prop_ok:
        if verbose:
            print(f"[estimators] ProPPush root: {diff_root(gripper)}")
        for v in variants:
            want.append(f"{v}_diffusion")
            try:
                est = ProPPushEstimator.from_variant(v, root=diff_root(gripper), tf_root=root,
                                                     device=device, gripper=gripper)
            except Exception as exc:                        # noqa: BLE001
                print(f"[estimators] [skip] {v}_diffusion: {type(exc).__name__}: {exc}")
                continue
            bank[f"{v}_diffusion"] = est
            if verbose:
                print(est.describe())
    if verbose:
        print(loaded_folders(bank, gripper))
        print(f"[estimators] {len(bank)}/{len(want)} loaded: {list(bank)}")
        if backends == "both":
            half = [v for v in variants if (v in bank) != (f"{v}_diffusion" in bank)]
            if half:
                print(f"[estimators] [note] only one half of the pair loaded for: {half}")
    return bank


def loaded_folders(bank, gripper=None):
    """The run folder of every loaded estimator, one per line (ProPPush: its diffusion
    run and the frozen PhyPush run inside it), plus the weight file used."""
    lines = ["=" * 78, f" LOADED MODEL FOLDERS  (start mode {START_MODE}, gripper "
                       f"{gripper or DEFAULT_GRIPPER})", "=" * 78]
    for k, est in bank.items():
        if getattr(est, "backend", "") == "diffusion":
            lines.append(f"  {k:<28} ProPPush {est.run_dir}")
            lines.append(f"  {'':<28}   weights {os.path.basename(est.weights)}")
            lines.append(f"  {'':<28}   PhyPush {est.guide.run_dir}  "
                         f"({os.path.basename(est.guide.weights)})")
        else:
            lines.append(f"  {k:<28} PhyPush  {est.run_dir}")
            lines.append(f"  {'':<28}   weights {os.path.basename(est.weights)}")
    lines.append("=" * 78)
    return "\n".join(lines)


def estimate_all(bank, window):
    """{variant: result or {'error': message}} for one push."""
    out = {}
    for v, est in bank.items():
        try:
            out[v] = est.estimate(window)
        except Exception as exc:                            # noqa: BLE001
            out[v] = {"variant": v, "error": f"{type(exc).__name__}: {exc}"}
    return out


# =============================================================================
# OFFLINE CHECK  (no robot needed)
#
#   python -m active_proppush.estimators
#       load every variant and print what each one reads
#   python -m active_proppush.estimators path/to/trial1_..._100steps.csv [...]
#       estimate from saved pushes: the is_inference_region rows, as evaluation does
# =============================================================================
def window_from_csv(path):
    """The 60 inference-window rows of a *_100steps.csv, as a window dict."""
    import pandas as pd
    tab = pd.read_csv(path)
    tab = tab[tab["is_inference_region"] > 0.5]
    return {c: tab[c].to_numpy(float) for c in tab.columns}


def _main(argv):
    bank = load_estimators()
    for path in argv:
        print(f"\n{path}")
        for v, r in estimate_all(bank, window_from_csv(path)).items():
            if "error" in r:
                print(f"  {v:<20} [error] {r['error']}")
            else:
                z = ", ".join(f"{c} {val:+.2f}" for c, val in r["z"].items())
                band = (f"  [{r['m_lo']:.3f}, {r['m_hi']:.3f}] kg / [{r['mu_lo']:.4f}, "
                        f"{r['mu_hi']:.4f}]" if "m_lo" in r else "")
                print(f"  {v:<28} m {r['m_est']:.3f} kg   mu {r['mu_est']:.4f}{band}"
                      + (f"   z: {z}" if z else "")
                      + ("   <-- arm input outside training range" if r["z_warn"] else ""))


if __name__ == "__main__":
    import sys
    _main(sys.argv[1:])