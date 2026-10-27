"""SEN0581 campaign PLAN step 11 -- train the reconstruction-probe nets (plain torch; NO Isaac / Kit).

Per rig: ``recon_lib.ReconNet`` (the omni student's depth backbone -- shared conv per camera image -> combination MLP
with the 87-column proprio -> a small head), TRAINED FROM SCRATCH (never F19 weights), regressing the 12 foot-ring
patches (primary; 12 x 113 heights relative to the median footpad terrain) and the teacher's 108-cell scan
(auxiliary, weight ``--scan-weight``) from the 4 delivered images + proprio of one sample. Arms:

* ``<rig>__100__s<seed>``  every rig of ``--rigs`` at 100 x 100, seeds ``--seeds``;
* ``ZERO__100__s<seed>``   the zero-depth control: the SAME net with the images zeroed (both channels), seeds
                           ``--zero-seeds`` (it reads the first rig's samples; the images never reach it);
* ``SHUF__100__s<seed>``   OPTIONAL (``--shuffle-seeds``, default none): the first rig's images through the same
                           net, but every sample reads ANOTHER sample's images (a fixed map half a random cycle away)
                           -- an input-statistics-matched null that the zero-depth net is not (see README);
* ``<rig>__50__s<seed>``   the resolution arm for ``--res-rig``: the 50 x 50 bin-then-corrupt images through the SAME
                           net (the fixed 21 x 21 feature pool makes the parameter count identical; its 100 x 100
                           partner is ``<rig>__100__s<seed>``), seeds ``--res-seeds``.

Data: every row under ``--data`` (``runs/<tag>/<row>/recon`` + the row's harness stamp), each sample joined to the
raw npz by ``probe_isaac/p8_data.join`` (bitwise joint_pos alignment, valid steps only, command category, stance
bin). Splits by EPISODE (``recon_lib.split_of``; identical for every rig / seed / arm): test 30 %, validation 15 % of
the rest (early stopping; carved from training episodes only), train the remainder. Deterministic: fixed seeds,
``torch.use_deterministic_algorithms(True)``, cuDNN deterministic, the deterministic matmul pool.

    CUDA_VISIBLE_DEVICES=... ~/krabby/isaac_venv/bin/python -B s81_recon_train.py --data runs/<tag> --out train/<name>
        --rigs R_A,R_B,R_C,C0 [--seeds 1,2] [--zero-seeds 1,2] [--res-rig R_A] [--res-seeds 1,2] [--rows ...]
        [--pilot] [--device cuda] [--max-epochs 40] [--min-epochs 40] [--patience 4] [--batch 256] [--lr 2e-3]
        [--lr-sched onecycle] [--loss-beta 1.0] [--input-norm centred] [--feat-norm ln] [--micro-batch 64]
        [--gpu-mem-frac 0] [--skip-test] [--max-minutes 0]

``--pilot`` (checklist 11): rows = holes only, ONE rig (the first of ``--rigs``) + the zero-depth net, no resolution
arm. Nets already finished (``nets/<id>/test.npz``; with ``--skip-test`` ``val.npz``) are skipped unless ``--force``.
Writes ``out/train_meta.json``, ``out/split.json``, ``out/nets/<id>/{model.pt, log.json, val.npz, test.npz}``
(``val.npz`` = the same per-sample metrics on the VALIDATION episodes; ``--skip-test`` never touches the test split).

Training procedure (defaults = the 2026-10-27 fix, chosen on the pilot's train / validation episodes only; README
"Trainer fix"): smooth-L1 beta 10 cm (``--loss-beta 1.0``), one-cycle cosine LR peaking at 2e-3, 40 epochs with no
early stopping before epoch 40 (best-validation checkpoint kept), centred image input, parameter-free LayerNorm on
each camera's feature, 64-sample gradient-accumulation chunks. The pre-fix procedure is
``--loss-beta 0.2 --lr 5e-4 --lr-sched none --max-epochs 30 --min-epochs 0 --input-norm none --feat-norm none``.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recon_lib as RL  # noqa: E402

ARR_KEYS = ("idx", "prop", "scan", "ring", "cmd", "joint_pos", "zref", "tz_feet")
#: A ring cell is a HAZARD cell when its height is more than this off the footpad-terrain reference (the secondary
#: ``hazard_mae`` metric: the error on those cells only; NaN for a sample with none).
HAZARD_M = 0.05
#: The fixed procedure (2026-10-27 amendment, chosen on the pilot's TRAIN / VALIDATION episodes only; see README
#: "Trainer fix"). ``--loss-beta 0.2 --lr 5e-4 --lr-sched none --max-epochs 30 --min-epochs 0 --input-norm none
#: --feat-norm none`` reproduces the pre-fix (pilot) procedure.
LOSS_BETA = 1.0


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ============================================================================================ data
def find_rows(data: Path, rows=None):
    out = []
    for d in sorted(Path(data).iterdir()):
        m = d / "recon" / "recon_meta.json"
        if d.is_dir() and m.exists() and (rows is None or d.name in rows):
            if json.loads(m.read_text()).get("complete") is True:
                out.append(d)
    if rows is not None:
        missing = set(rows) - {d.name for d in out}
        if missing:
            raise SystemExit(f"rows {sorted(missing)} have no complete recon/recon_meta.json under {data}")
    if not out:
        raise SystemExit(f"no complete rows under {data}")
    return out


def load_row(row_dir: Path):
    """Non-image arrays of one row, joined to its stamp; returns a dict (kept samples only) + a report."""
    P8D = RL.p8_data()
    rec = row_dir / "recon"
    meta = json.loads((rec / "recon_meta.json").read_text())
    parts = sorted(rec.glob("part_w*.npz"))
    arr = {k: [] for k in ARR_KEYS}
    for f in parts:
        z = np.load(f)
        for k in ARR_KEYS:
            arr[k].append(z[k])
    arr = {k: np.concatenate(v, 0) for k, v in arr.items()}
    sc = meta["argv"][meta["argv"].index("--scenario") + 1] if "--scenario" in meta["argv"] else None
    stamp = P8D.find_stamp(row_dir, sc) or P8D.find_stamp(row_dir, None)
    if stamp is None:
        raise SystemExit(f"{row_dir}: no harness stamp")
    lab, keep, rep, frames, rm = P8D.join(arr, stamp)
    # ground-truth cross-check: our footpad-terrain median vs the harness's own terrain_z median (order-free)
    zr_h = np.median(frames["terrain_z"][keep].astype(np.float64), 1)
    dz = np.abs(arr["zref"][keep].astype(np.float64) - zr_h)
    rep["gt_zref_vs_raw_terrain_z"] = {"max_abs_m": float(np.nanmax(dz)) if len(dz) else None,
                                      "median_abs_m": float(np.nanmedian(dz)) if len(dz) else None}
    ring = arr["ring"][keep].astype(np.float32)
    rep["ring_nan_frac"] = float(np.isnan(ring).mean()) if len(ring) else None
    out = {k: arr[k][keep] for k in ARR_KEYS}
    out.update(row=np.full(int(keep.sum()), row_dir.name), episode=lab["episode"][keep].astype(np.int64),
               t=lab["t"][keep].astype(np.int64), cat=lab["cat"][keep].astype(np.int64),
               sbin=lab["sbin"][keep].astype(np.int64), h=lab["h"][keep].astype(np.float32))
    out["split"] = np.array([RL.split_of(r, e) for r, e in zip(out["row"], out["episode"])])
    rep.update(row=row_dir.name, stamp=str(stamp), parts=len(parts), samples_raw=int(len(arr["idx"])),
               bytes=int(sum(f.stat().st_size for f in parts)), meta=str(rec / "recon_meta.json"))
    return out, keep, meta, rep


def load_images(row_dir: Path, keep: np.ndarray, cam_ids, res: int) -> np.ndarray:
    """(kept N, 4, res, res) uint8 for the camera columns ``cam_ids`` (one rig) of one row."""
    key = "img100" if res == 100 else "img50"
    chunks = []
    for f in sorted((row_dir / "recon").glob("part_w*.npz")):
        z = np.load(f)
        chunks.append(z[key][:, list(cam_ids)])
    return np.concatenate(chunks, 0)[keep]


def concat_rows(rows_data):
    keys = rows_data[0].keys()
    return {k: np.concatenate([d[k] for d in rows_data], 0) for k in keys}


# ============================================================================================ training
def set_det(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class Batches:
    """Device-resident data for one net: uint8 images (or None for the zero-depth net), normalised proprio, targets."""

    def __init__(self, D, imgs, idx_split, dev, prop_mu, prop_sd, res, img_map=None, input_norm="none"):
        self.dev = dev
        self.input_norm = input_norm
        self.res = res
        self.imgs = None if imgs is None else torch.from_numpy(imgs).to(dev)
        self.img_map = None if img_map is None else torch.as_tensor(img_map, device=dev)
        self.prop = ((torch.from_numpy(D["prop"].astype(np.float32)) - prop_mu) / prop_sd).to(dev)
        self.ring = torch.from_numpy(D["ring"].astype(np.float32).reshape(len(D["ring"]), -1)).to(dev)
        self.scan = torch.from_numpy(D["scan"].astype(np.float32)).to(dev)
        self.split = idx_split

    def get(self, ids: torch.Tensor):
        if self.imgs is None:          # zero-depth net: a stride-0 zero view (ReconNet never reads its values)
            x = torch.zeros((1, 1, 2, self.res, self.res), device=self.dev).expand(len(ids), 4, -1, -1, -1)
        else:
            x = RL.normalise_images(RL.unpack_u8(self.imgs[ids if self.img_map is None else self.img_map[ids]]),
                                    self.input_norm)
        return x, self.prop[ids], self.ring[ids], self.scan[ids]


def loss_fn(pr, ps, ring, scan, scan_w, beta=LOSS_BETA):
    """Smooth-L1 (Huber) of the ring (in ``RING_SCALE`` units, NaN cells masked) + ``scan_w`` x the scan's.

    ``beta`` is the quadratic-zone half-width in the scaled units (1.0 = 10 cm on the ring). The pre-fix value 0.2
    (2 cm) makes the loss L1 on every hazard cell (~-34 cm pits) and on most 1-2 cm ripples, i.e. a conditional-median
    objective on cells that are 0 in > 96 % of samples: the flat prior is a deep basin the pilot nets never left."""
    m = torch.isfinite(ring)
    tgt = torch.where(m, ring, torch.zeros_like(ring)) * RL.RING_SCALE
    lr = F.smooth_l1_loss(pr, tgt, reduction="none", beta=beta)
    lr = (lr * m).sum() / m.sum().clamp_min(1)
    ls = F.smooth_l1_loss(ps, scan, reduction="mean", beta=beta)
    return lr + scan_w * ls, lr, ls


@torch.no_grad()
def evaluate(net, B: Batches, ids: np.ndarray, bs=128):
    """Per-sample predictions -> ring abs errors (m) (N, 12, K) with NaN on missing gt, scan abs error (N,)."""
    net.eval()
    errs, scan_e, pr_all = [], [], []
    for k in range(0, len(ids), bs):
        t = torch.as_tensor(ids[k:k + bs], device=B.dev)
        x, p, r, s = B.get(t)
        pr, ps = net(x, p)
        pr = pr / RL.RING_SCALE
        e = torch.where(torch.isfinite(r), (pr - torch.nan_to_num(r)).abs(), torch.full_like(r, float("nan")))
        errs.append(e.cpu().numpy())
        scan_e.append((ps - s).abs().mean(-1).cpu().numpy())
    net.train()
    if not errs:
        return np.zeros((0, RL.N_RINGS, 113)), np.zeros(0)
    e = np.concatenate(errs, 0)
    return e.reshape(len(e), RL.N_RINGS, -1), np.concatenate(scan_e, 0)


def val_metrics(net, B: Batches, D, ids, bs):
    """(ring MAE, hazard MAE) on ``ids`` (m): the sample means of the per-sample ring MAE and of the per-sample MAE over
    the hazard cells (|h| > HAZARD_M; samples without one skipped), as stored in ``test.npz``."""
    ev, _ = evaluate(net, B, ids, bs)
    if not len(ev):
        return float("nan"), float("nan")
    e = ev.reshape(len(ev), -1)
    haz = np.abs(D["ring"][ids].astype(np.float32).reshape(len(ids), -1)) > HAZARD_M
    hm = nanmean_rows(np.where(haz, e, np.nan))
    with np.errstate(invalid="ignore"):
        return float(np.nanmean(nanmean_rows(e))), (float(np.nanmean(hm)) if np.isfinite(hm).any() else float("nan"))


def nanmean_rows(e):
    m = np.isfinite(e)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m.sum(-1) > 0, np.where(m, e, 0).sum(-1) / np.maximum(m.sum(-1), 1), np.nan)


def shuffle_map(n: int) -> np.ndarray:
    """The shuffled-image control's fixed map: sample i reads the images of sample map[i], half a random cycle away
    (seed 811, the same for every seed / run), so a sample almost never sees its own episode's images."""
    order = np.random.default_rng(811).permutation(n)
    m = np.empty(n, dtype=np.int64)
    m[order] = order[(np.arange(n) + n // 2) % n]
    return m


def save_split_npz(path: Path, net, B: Batches, D, ids: np.ndarray, bs: int):
    """Per-sample metrics of ``net`` on the samples ``ids`` -> ``path`` (the reader's ``test.npz`` layout); returns the
    (N, 12, 113) abs errors (m)."""
    e, se = evaluate(net, B, ids, bs)
    gt = D["ring"][ids].astype(np.float32)
    flat = np.abs(gt)                                                                # predict "flat" (0) everywhere
    haz = np.abs(gt) > HAZARD_M                                                      # terrain cells off the reference
    e_h = np.where(haz, e, np.nan)
    np.savez(path, row=D["row"][ids], episode=D["episode"][ids], t=D["t"][ids], cat=D["cat"][ids],
             sbin=D["sbin"][ids], ring_mae=nanmean_rows(e.reshape(len(e), -1)),
             feet_mae=nanmean_rows(e[:, :6].reshape(len(e), -1)), anchor_mae=nanmean_rows(e[:, 6:].reshape(len(e), -1)),
             per_ring_mae=nanmean_rows(e), scan_mae=se,
             hazard_mae=nanmean_rows(e_h.reshape(len(e), -1)), hazard_frac=haz.reshape(len(e), -1).mean(-1),
             flat_ring_mae=nanmean_rows(flat.reshape(len(flat), -1)),
             flat_feet_mae=nanmean_rows(flat[:, :6].reshape(len(flat), -1)),
             flat_anchor_mae=nanmean_rows(flat[:, 6:].reshape(len(flat), -1)))
    return e


def train_one(net_id, D, imgs, a, dev, out_dir: Path, seed: int, zero: bool, res: int, shuffle: bool = False):
    nd = out_dir / "nets" / net_id
    done = (nd / "val.npz" if a.skip_test else nd / "test.npz").exists() and (nd / "log.json").exists()
    if done and not a.force:
        print(f"[train] {net_id}: done, skipped", flush=True)
        return json.loads((nd / "log.json").read_text())
    nd.mkdir(parents=True, exist_ok=True)
    set_det(seed)
    tr = np.flatnonzero(D["split"] == "train")
    va = np.flatnonzero(D["split"] == "val")
    te = np.flatnonzero(D["split"] == "test")
    if a.max_train_samples and len(tr) > a.max_train_samples:
        tr = np.sort(np.random.default_rng(seed).choice(tr, a.max_train_samples, replace=False))
    pm = torch.from_numpy(D["prop"][tr].astype(np.float32).mean(0))
    ps_ = torch.from_numpy(D["prop"][tr].astype(np.float32).std(0))
    ps_ = torch.where(ps_ > 1e-6, ps_, torch.ones_like(ps_))
    B = Batches(D, None if zero else imgs, None, dev, pm, ps_, res,
                img_map=shuffle_map(len(D["idx"])) if shuffle else None, input_norm=a.input_norm)
    net = RL.ReconNet(latent=a.latent, zero_depth=zero, feat_norm=a.feat_norm).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps_per_ep = (len(tr) + a.batch - 1) // a.batch
    sched = None
    if a.lr_sched == "onecycle":
        # cosine one-cycle: warm up to --lr over the first --pct-start of the steps, anneal to ~0 by --max-epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, a.max_epochs * steps_per_ep),
                                                    pct_start=a.pct_start)
    micro = a.micro_batch if a.micro_batch and a.micro_batch < a.batch else a.batch
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    best, best_ep, bad, hist = float("inf"), -1, 0, []
    t_start = time.time()
    n_seen = 0
    for ep in range(a.max_epochs):
        t0 = time.time()
        perm = torch.from_numpy(tr)[torch.randperm(len(tr), generator=g)]
        tot = 0.0
        nb = 0
        for k in range(0, len(perm), a.batch):
            ids = perm[k:k + a.batch].to(dev)
            opt.zero_grad(set_to_none=True)
            loss_b = 0.0
            # gradient accumulation over micro-batches: the same batch-mean gradient as one pass over the batch (the
            # net has no batch statistics), with a bounded activation peak (100 px: ~3.5 GB per 256 samples)
            for j in range(0, len(ids), micro):
                sub = ids[j:j + micro]
                x, p, r, s = B.get(sub)
                pr, pscan = net(x, p)
                loss, lr_, ls_ = loss_fn(pr, pscan, r, s, a.scan_weight, beta=a.loss_beta)
                (loss * (len(sub) / len(ids))).backward()
                loss_b += float(loss) * len(sub) / len(ids)
            opt.step()
            if sched is not None and sched.last_epoch < sched.total_steps:
                sched.step()
            tot += loss_b
            nb += 1
            n_seen += len(ids)
            if a.max_minutes and (time.time() - t_start) > 60 * a.max_minutes:
                break
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_ep = time.time() - t0
        vmae, vhaz = val_metrics(net, B, D, va, a.eval_batch)
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_ring_mae_m": vmae, "val_hazard_mae_m": vhaz,
                     "lr": opt.param_groups[0]["lr"], "epoch_s": t_ep,
                     "samples_per_s": nb * a.batch / max(t_ep, 1e-9)})
        print(f"[train] {net_id} ep {ep} loss {tot / max(nb, 1):.4f} val ring MAE {vmae * 100:.2f} cm "
              f"hazard {vhaz * 100:.1f} cm ({t_ep:.1f} s, {hist[-1]['samples_per_s']:.0f} samples/s)", flush=True)
        if len(va) == 0:          # no validation episode (tiny smoke data only): no early stopping, keep the last state
            torch.save(net.state_dict(), nd / "model.pt")
            best_ep = ep
            continue
        if vmae < best - 1e-5:    # the checkpoint is always the best-validation epoch
            best, best_ep, bad = vmae, ep, 0
            torch.save(net.state_dict(), nd / "model.pt")
        else:
            bad += 1
        # early stopping only after --min-epochs (the pilot nets stopped at epoch 8, before the image pathway engaged)
        if ep + 1 >= a.min_epochs and bad >= a.patience:
            break
        if a.max_minutes and (time.time() - t_start) > 60 * a.max_minutes:
            print(f"[train] {net_id}: time budget {a.max_minutes} min reached", flush=True)
            break
    if (nd / "model.pt").exists():
        net.load_state_dict(torch.load(nd / "model.pt", map_location=dev))
    # the best-validation checkpoint's per-sample metrics on the VALIDATION episodes (same layout as test.npz; the
    # procedure is judged on these), then -- unless --skip-test -- on the held-out TEST episodes (the STOP-C input)
    save_split_npz(nd / "val.npz", net, B, D, va, a.eval_batch)
    e = None
    if not a.skip_test:
        e = save_split_npz(nd / "test.npz", net, B, D, te, a.eval_batch)
    log = {"net": net_id, "seed": seed, "zero_depth": zero, "shuffled_images": shuffle, "res": res, "n_params": RL.n_params(net),
           "best_epoch": best_ep, "best_val_ring_mae_m": best,
           "best_val_hazard_mae_m": next((h["val_hazard_mae_m"] for h in hist if h["epoch"] == best_ep), None), "epochs_run": len(hist), "history": hist,
           "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
           "test_ring_mae_m_mean": (float(np.nanmean(nanmean_rows(e.reshape(len(e), -1)))) if len(e) else None)
           if e is not None else "skipped (--skip-test)",
           "wall_s": time.time() - t_start, "samples_seen": n_seen, "device": str(dev),
           "args": {k: v for k, v in vars(a).items()}}
    (nd / "log.json").write_text(json.dumps(log, indent=1, default=str))
    del B, net, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return log


# ============================================================================================ main
def main():
    ap = argparse.ArgumentParser(description="PLAN step 11 reconstruction-probe trainer (plain torch).")
    ap.add_argument("--data", required=True, help="runs/<tag> (row dirs with recon/ + the harness stamp)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rigs", required=True, help="comma list; must be rigs of every row's recon_meta")
    ap.add_argument("--rows", default=None, help="comma list (default: every complete row)")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--zero-seeds", default="1,2")
    ap.add_argument("--shuffle-seeds", default="", help="OPTIONAL extra control SHUF: the first rig's images, each "
                    "sample fed another sample's (fixed map); default none")
    ap.add_argument("--res-rig", default=None)
    ap.add_argument("--res-seeds", default="1,2")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-epochs", type=int, default=40, help="pre-fix: 30")
    ap.add_argument("--min-epochs", type=int, default=40, help="no early stopping before this many epochs (the best-"
                    "validation checkpoint is kept either way); pre-fix: 0")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=64, help="gradient-accumulation chunk (exact: no batch stats); "
                    "0 = whole batch")
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3, help="peak LR of the one-cycle schedule (pre-fix: 5e-4, "
                    "constant)")
    ap.add_argument("--lr-sched", default="onecycle", choices=("onecycle", "none"), help="pre-fix: none")
    ap.add_argument("--pct-start", type=float, default=0.1)
    ap.add_argument("--loss-beta", type=float, default=LOSS_BETA, help="smooth-L1 beta in RING_SCALE units "
                    "(1.0 = 10 cm); pre-fix: 0.2")
    ap.add_argument("--input-norm", default="centred", choices=RL.INPUT_NORMS, help="pre-fix: none")
    ap.add_argument("--feat-norm", default="ln", choices=RL.ReconNet.FEAT_NORMS, help="pre-fix: none")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.0, help="torch.cuda.set_per_process_memory_fraction "
                    "(0 = no cap); e.g. 0.25 while an Isaac collection shares the GPU")
    ap.add_argument("--latent", type=int, default=32)
    ap.add_argument("--scan-weight", type=float, default=0.5)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="per-net wall budget (0 = none; smoke only)")
    ap.add_argument("--max-train-samples", type=int, default=0, help="subsample training samples (smoke only)")
    ap.add_argument("--only", default=None, help="comma list of net ids to train (others skipped)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-test", action="store_true", help="never evaluate the TEST episodes (procedure development "
                    "on train / validation only): nets/<id>/val.npz is written, test.npz is not")
    a = ap.parse_args()
    rigs = [r for r in a.rigs.split(",") if r]
    rows = None if a.rows is None else [r for r in a.rows.split(",") if r]
    if a.pilot:
        rows, rigs, a.res_rig = ["holes"], rigs[:1], None
    seeds = [int(s) for s in a.seeds.split(",") if s]
    zseeds = [int(s) for s in a.zero_seeds.split(",") if s]
    shseeds = [int(s) for s in a.shuffle_seeds.split(",") if s]
    rseeds = [int(s) for s in a.res_seeds.split(",") if s]
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda" and a.gpu_mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    row_dirs = find_rows(Path(a.data), rows)
    rows_data, keeps, metas, reps = [], [], [], []
    for rd in row_dirs:
        d, k, m, rep = load_row(rd)
        for r in rigs + ([a.res_rig] if a.res_rig else []):
            if r not in m["rigs"]:
                raise SystemExit(f"{rd.name}: rig {r} was not collected (rigs {list(m['rigs'])})")
        rows_data.append(d), keeps.append(k), metas.append(m), reps.append(rep)
        print(f"[train] row {rd.name}: {len(d['idx'])} samples kept of {rep['samples_raw']} "
              f"({rep['episodes']} episodes; split test/val/train = "
              f"{[int((d['split'] == s).sum()) for s in ('test', 'val', 'train')]}); gt check "
              f"{rep['gt_zref_vs_raw_terrain_z']}", flush=True)
    D = concat_rows(rows_data)
    split = {}
    for r, e, s in zip(D["row"], D["episode"], D["split"]):
        split.setdefault(str(r), {}).setdefault(s, set()).add(int(e))
    (out / "split.json").write_text(json.dumps({r: {s: sorted(v) for s, v in d.items()} for r, d in split.items()},
                                               indent=1))
    plan = [(f"{r}__100__s{s}", r, s, False, 100, False) for r in rigs for s in seeds]
    plan += [(f"ZERO__100__s{s}", rigs[0], s, True, 100, False) for s in zseeds]
    plan += [(f"SHUF__100__s{s}", rigs[0], s, False, 100, True) for s in shseeds]
    if a.res_rig:
        plan += [(f"{a.res_rig}__50__s{s}", a.res_rig, s, False, 50, False) for s in rseeds]
    if a.only:
        keep_ids = set(a.only.split(","))
        plan = [p for p in plan if p[0] in keep_ids]
    meta = {"tool": "s81_recon_train.py", "started_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
            "args": vars(a), "rows": [rd.name for rd in row_dirs], "row_reports": reps, "plan": [p[0] for p in plan],
            "n_samples": int(len(D["idx"])), "split_counts": {s: int((D["split"] == s).sum())
                                                              for s in ("train", "val", "test")},
            "split_episodes": {r: {s: len(v) for s, v in d.items()} for r, d in split.items()},
            "rig_cameras": {r: [metas[0]["cameras"][i]["name"] for i in metas[0]["rigs"][r]]
                            for r in rigs + ([a.res_rig] if a.res_rig else [])},
            "device": str(dev), "sha256": {"trainer": _sha(Path(__file__)), "recon_lib": _sha(HERE / "recon_lib.py")}}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    logs = []
    cur, imgs = None, None
    for net_id, rig, seed, zero, res, shuf in plan:
        if not zero and cur != (rig, res):
            imgs = None
            cur = (rig, res)
            t0 = time.time()
            imgs = np.concatenate([load_images(rd, k, m["rigs"][rig], res)
                                   for rd, k, m in zip(row_dirs, keeps, metas)], 0)
            print(f"[train] images {rig}@{res}: {imgs.shape} {imgs.nbytes / 2**30:.2f} GiB "
                  f"({time.time() - t0:.1f} s)", flush=True)
        logs.append(train_one(net_id, D, None if zero else imgs, a, dev, out, seed, zero, res, shuf))
    meta["ended_utc"] = datetime.now(timezone.utc).isoformat()
    meta["nets"] = {lg["net"]: {k: lg.get(k) for k in ("best_epoch", "best_val_ring_mae_m", "best_val_hazard_mae_m",
                                                        "test_ring_mae_m_mean", "epochs_run", "wall_s", "n_params")}
                    for lg in logs}
    meta["complete"] = True
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"[train] done: {len(logs)} nets -> {out}", flush=True)


if __name__ == "__main__":
    main()
