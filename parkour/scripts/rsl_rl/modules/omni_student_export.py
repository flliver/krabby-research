"""Deploy export of the omni depth student (Task 4 pipeline, step 4 / M1b, DESIGN B5). DEFAULT OFF.

Two graphs, each written as TorchScript (``.pt``, ``torch.jit.trace``) AND ONNX (``.onnx``), into the
``exported_deploy/`` directory ``play.py`` / ``play_stream_video.py`` already use for the forward student:

``depth_latest``  ``(depth_image (1, K=4, 58, 87), proprioception (1, 89), h_in (1, 1, 512))``
                  ``-> (depth_latent (1, 32), h_out (1, 1, 512))``
                  The GRU state is an explicit input / output (the forward ``depth_latest.onnx`` is
                  stateless and drops it -- DESIGN B5's "an M15 item"), so the graph is usable as is: the
                  runtime keeps ``h``, feeds ``h_out`` back at the next encode and zeroes it at a reset. The
                  constant field pair is written into proprio cols 11-12 inside the graph.
``policy``        ``(obs (1, 1149), depth_latent (1, 32)) -> actions (1, 18)``
                  The SAME :class:`~.omni_student_step.OmniStudentObsPrep` the sim step runs (field pair on
                  the current step + 10 history frames, estimator into cols 207-215), then the depth actor.
                  The input ``obs`` is not modified (the forward exporter writes its input in place).

Runtime contract (also written to ``omni_student_io.json``): encode every ``DEPTH_PERIOD`` (5) policy steps
and hold the latent in between; camera order front, left, right, rear; images normalised
``clip(d, 2 m) / 2 - 0.5``; raw actions are clipped to +-1 (``clip_actions``) before the action term, as in
training.

The camera layout drives the encoder graph (``omni_student_step.camera_layout``; experiments/
2026-10-27_s81_student/DESIGN.md step 2). v0: everything above, byte for byte. A mixed rig (ZED + SEN0581,
``RecurrentMixedDepthBackbone``): ``depth_latest`` takes ``(depth_image (1, K_a, 58, 87), depth_s81 (1, K_b, c, r,
w), proprioception (1, 89), h_in (1, 1, 512))``; ``depth_image`` is the ZED alone (``camera_groups``), ``depth_s81``
the SEN0581 groups (``s81_camera_groups``) with channel 0 = ``clip((d - 0.15) / (far_run - 0.15), 0, 1)`` on valid
pixels else 0 and channel 1 = the validity mask (``s81_normalisation``); the io json also records
``camera_rig`` and every ``camera_knobs`` value the student was trained under.
"""

from __future__ import annotations

import copy
import inspect
import json
import os

import torch
import torch.nn as nn

from .omni_student_step import (
    DEPTH_PERIOD,
    FIELD_TILE_FLAGS,
    OBS_WIDTH,
    TILE_FLAG_COLS,
    OmniStudentObsPrep,
    camera_layout,
    is_omni_student,
    normalise_layout,
    v0_layout,
)

ONNX_OPSET = 17
#: The SEN0581 depth channel's normalisation floor (m; ``omni_camera_s81.DEPTH_NORM_FLOOR_M``, pinned by a unit test).
S81_DEPTH_NORM_FLOOR_M = 0.15


class OmniDepthEncoderExport(nn.Module):
    """``(depth, proprio, h_in) -> (latent, h_out)``: ``RecurrentMultiDepthBackbone.step`` with the field pair."""

    def __init__(self, depth_encoder: nn.Module):
        super().__init__()
        # the live GRU state is not part of the export (and a non-leaf / inference tensor cannot be deep-copied)
        held = depth_encoder.hidden_states
        depth_encoder.hidden_states = torch.zeros(1, 0, int(depth_encoder.recurrent_size))
        try:
            self.encoder = copy.deepcopy(depth_encoder).cpu().eval()
        finally:
            depth_encoder.hidden_states = held
        self.encoder.grad_checkpoint = False
        num_prop = int(self.encoder.num_prop)
        mask = torch.zeros(1, num_prop, dtype=torch.bool)
        fill = torch.zeros(1, num_prop)
        for col, val in zip(TILE_FLAG_COLS, FIELD_TILE_FLAGS):
            mask[0, col] = True
            fill[0, col] = float(val)
        self.register_buffer("flag_mask", mask, persistent=False)
        self.register_buffer("flag_fill", fill, persistent=False)

    def forward(self, depth_image, proprioception, h_in):
        prop = torch.where(self.flag_mask, self.flag_fill, proprioception)
        return self.encoder.step(depth_image, prop, h_in)


class OmniMixedDepthEncoderExport(OmniDepthEncoderExport):
    """``(depth_image, depth_s81, proprio, h_in) -> (latent, h_out)``: ``RecurrentMixedDepthBackbone.step`` with
    the field pair (the two image inputs of a mixed rig, ZED first)."""

    def forward(self, depth_image, depth_s81, proprioception, h_in):
        prop = torch.where(self.flag_mask, self.flag_fill, proprioception)
        return self.encoder.step((depth_image, depth_s81), prop, h_in)


class OmniDeployPolicyExport(nn.Module):
    """``(obs, depth_latent) -> actions``: the sim step's observation prep + the depth actor."""

    def __init__(self, depth_actor: nn.Module, estimator: nn.Module, *, num_prop: int, num_scan: int,
                 num_priv_explicit: int):
        super().__init__()
        self.actor = copy.deepcopy(depth_actor).cpu().eval()
        self.prep = OmniStudentObsPrep(copy.deepcopy(estimator).cpu().eval(), num_prop=num_prop,
                                       num_scan=num_scan, num_priv_explicit=num_priv_explicit)

    def forward(self, obs, depth_latent):
        return self.actor(self.prep(obs), True, depth_latent)


def dummy_inputs(encoder_export: OmniDepthEncoderExport, *, image_shape=(58, 87), num_cameras=None,
                 obs_width=OBS_WIDTH, latent_dim=None, seed: int | None = None):
    """``(encoder_inputs, policy_inputs)`` for batch 1 (zeros, or seeded normals when ``seed`` is given).

    A mixed-rig encoder export gets two image inputs, ``(1, K_a, *image_shape)`` and ``(1, K_b, *s81_shape)``
    (``num_cameras`` then overrides ``K_a``)."""
    enc = encoder_export.encoder
    mixed = isinstance(encoder_export, OmniMixedDepthEncoderExport)
    k = int((enc.num_mono if mixed else enc.num_cameras) if num_cameras is None else num_cameras)
    latent = int(enc.latent_dim if latent_dim is None else latent_dim)
    gen = None if seed is None else torch.Generator().manual_seed(int(seed))

    def t(*shape):
        return torch.zeros(*shape) if gen is None else torch.randn(*shape, generator=gen)

    images = (t(1, k, *image_shape), t(1, int(enc.num_s81), *enc.s81_shape)) if mixed else (t(1, k, *image_shape),)
    encoder_inputs = (*images, t(1, int(enc.num_prop)), t(1, 1, int(enc.recurrent_size)))
    policy_inputs = (t(1, obs_width), t(1, latent))
    return encoder_inputs, policy_inputs


def _onnx_export(module, inputs, path, input_names, output_names) -> None:
    kwargs = dict(export_params=True, opset_version=ONNX_OPSET, input_names=input_names,
                  output_names=output_names, dynamic_axes={}, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # the TorchScript exporter (the forward exports use it too)
    torch.onnx.export(module, inputs, path, **kwargs)


def export_omni_student(depth_actor, estimator, depth_encoder, *, num_prop: int, num_scan: int,
                        num_priv_explicit: int, path: str, image_shape=(58, 87), onnx: bool = True,
                        zero_depth: bool = False, layout=None) -> dict:
    """Write ``policy.{pt,onnx}``, ``depth_latest.{pt,onnx}`` and ``omni_student_io.json`` under ``path``.

    ``layout`` = ``omni_student_step.camera_layout`` of the run's cfg (None: the v0 layout, today's files)."""
    layout = v0_layout() if layout is None else normalise_layout(layout)
    mixed = bool(layout["s81_groups"])
    enc_s81 = (int(getattr(depth_encoder, "num_s81", 0)), list(getattr(depth_encoder, "s81_shape", None) or []) or None)
    if enc_s81 != (len(layout["s81_groups"]), layout["s81_shape"]):
        raise ValueError(f"export_omni_student: the encoder takes {enc_s81[0]} s81 images of shape {enc_s81[1]}; the "
                         f"layout ({layout['rig']}) has {layout['s81_groups']} of shape {layout['s81_shape']}")
    os.makedirs(path, exist_ok=True)
    enc = (OmniMixedDepthEncoderExport if mixed else OmniDepthEncoderExport)(depth_encoder)
    pol = OmniDeployPolicyExport(depth_actor, estimator, num_prop=num_prop, num_scan=num_scan,
                                 num_priv_explicit=num_priv_explicit)
    enc_in, pol_in = dummy_inputs(enc, image_shape=image_shape)
    enc_names = ["depth_image", "proprioception", "h_in"]
    if mixed:
        enc_names.insert(1, "depth_s81")
    files = {}
    with torch.no_grad():
        files["depth_jit"] = os.path.join(path, "depth_latest.pt")
        torch.jit.trace(enc, enc_in, check_trace=False).save(files["depth_jit"])
        files["policy_jit"] = os.path.join(path, "policy.pt")
        torch.jit.trace(pol, pol_in, check_trace=False).save(files["policy_jit"])
        if onnx:
            files["depth_onnx"] = os.path.join(path, "depth_latest.onnx")
            _onnx_export(enc, enc_in, files["depth_onnx"], enc_names, ["depth_latent", "h_out"])
            files["policy_onnx"] = os.path.join(path, "policy.onnx")
            _onnx_export(pol, pol_in, files["policy_onnx"], ["obs", "depth_latent"], ["actions"])
    e = enc.encoder
    io = {
        "kind": "omni_depth_student",
        "camera_groups": list(layout["depth_groups"]),
        "depth_image": [1, int(e.num_mono if mixed else e.num_cameras), *[int(v) for v in image_shape]],
        "depth_normalisation": "clip(distance, 2.0 m) / 2.0 - 0.5",
        "proprioception": [1, int(e.num_prop)],
        "gru_hidden": [1, 1, int(e.recurrent_size)],
        "depth_latent": [1, int(e.latent_dim)],
        "obs": [1, OBS_WIDTH],
        "encode_every_policy_steps": DEPTH_PERIOD,
        "tile_flag_cols": list(TILE_FLAG_COLS),
        "field_tile_flags": list(FIELD_TILE_FLAGS),
        "estimator_cols": [int(num_prop) + int(num_scan), int(num_prop) + int(num_scan) + int(num_priv_explicit)],
        "actions_clip": 1.0,
        "onnx_opset": ONNX_OPSET if onnx else None,
        # a zeroed-depth diagnostic student (depth_encoder.zero_depth) was trained on all-zero images
        "trained_on_zero_depth": bool(zero_depth),
    }
    if mixed:
        far_run = float(layout["camera_knobs"]["far_run"])
        io.update({
            "camera_rig": layout["rig"],
            "s81_camera_groups": list(layout["s81_groups"]),
            "depth_s81": [1, int(e.num_s81), *[int(v) for v in e.s81_shape]],
            "s81_normalisation": {
                "channels": ["depth_norm", "valid"],
                "depth_norm": (f"clip((distance - {S81_DEPTH_NORM_FLOOR_M}) / ({far_run} - {S81_DEPTH_NORM_FLOOR_M}), "
                               "0, 1) on valid pixels, 0 on invalid"),
                "valid": "1.0 valid, 0.0 invalid",
                "floor_m": S81_DEPTH_NORM_FLOOR_M,
                "far_run_m": far_run,
            },
            "camera_knobs": dict(layout["camera_knobs"]),
        })
    files["io"] = os.path.join(path, "omni_student_io.json")
    with open(files["io"], "w") as fh:
        json.dump(io, fh, indent=1)
    return files


def export_omni_student_from_runner(runner, path: str, onnx: bool = True) -> dict:
    """:func:`export_omni_student` on a built omni-student runner (play.py / play_stream_video.py)."""
    if not is_omni_student(runner.cfg):
        raise ValueError("export_omni_student_from_runner: the runner cfg does not mark the omni student")
    est, de = runner.cfg["estimator"], runner.cfg["depth_encoder"]
    shape = tuple(int(v) for v in de.get("depth_shape", (58, 87)))
    return export_omni_student(runner.alg.depth_actor, runner.alg.estimator, runner.alg.depth_encoder,
                               num_prop=int(est["num_prop"]), num_scan=int(est["num_scan"]),
                               num_priv_explicit=int(est["num_priv_explicit"]), path=path,
                               image_shape=shape, onnx=onnx, zero_depth=bool(de.get("zero_depth", False)),
                               layout=camera_layout(de))
