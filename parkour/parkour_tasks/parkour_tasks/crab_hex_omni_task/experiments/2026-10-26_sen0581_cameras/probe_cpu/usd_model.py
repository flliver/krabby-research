"""crab.usda link meshes + forward kinematics from saved joint_pos (CPU, numpy only; no pxr / Kit).

Re-implements the audit premise probe (camplan/audit1/a/fk2.py, verified to 0.013 mm):
  * rest prim poses (orient + translate) of every link prim under the krabby root;
  * revolute joints rotate the child about the CHILD-prim pivot (child translate + R_child0 @ localPos1),
    axis = R_child0 @ localRot1 @ e_axis, expressed in the parent's rest frame;
  * the USD-R legs' Hip_Femur angle is negated (per-side sign convention found by the audit);
  * Footpad = fixed joint (rest relative pose).
Mesh geometry: Mesh prims (Hip / Femur / Tibia, triangles + quads fan-triangulated) and Cube prims
(Footpad: size 1 scaled (0.06, 0.06, 0.04); chassis body: scaled (0.7112, 1.2192, 0.3175)).
CamShaft cubes are excluded.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[6]
USD = WORKTREE / "assets" / "crab.usda"
LEG_TAGS = ("FL", "FR", "ML", "MR", "RL", "RR")
LINK_KINDS = ("Hip", "Femur", "Tibia", "Footpad")
# link order used everywhere: 0 = body, then leg-major (tag order above) x (Hip, Femur, Tibia, Footpad)
LINKS = ["body"] + [f"{t}_{k}" for t in LEG_TAGS for k in LINK_KINDS]
LINK_ID = {n: i for i, n in enumerate(LINKS)}
R_FLIP = tuple(f"{t}_Hip_Femur_RevoluteJoint" for t in ("FR", "MR", "RR"))


def qmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def qmat_batch(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(q.shape[:-1] + (3, 3))


def _vec(s):
    return np.array([float(x) for x in re.search(r"\((.*)\)", s).group(1).split(",")])


def _arr_of_vec(s):
    s = s.split("=", 1)[1]
    body = s[s.index("[") + 1: s.rindex("]")]
    return np.array([[float(x) for x in m.split(",")] for m in re.findall(r"\(([^)]*)\)", body)])


def _arr_int(s):
    s = s.split("=", 1)[1]
    body = s[s.index("[") + 1: s.rindex("]")]
    return np.array([int(x) for x in body.split(",") if x.strip()])


def parse_usd(path=USD):
    txt = open(path).read().split("\n")
    prims, joints = {}, {}
    cur = curj = None
    for line in txt:
        m = re.match(r"\s+def (Mesh|Cube) \"(\w+)\"", line)
        if m:
            cur = dict(kind=m.group(1), name=m.group(2), scale=np.ones(3), purpose="default")
            prims[cur["name"]] = cur
            curj = None
            continue
        m = re.match(r"\s+def Physics(Revolute|Fixed)Joint \"(\w+)\"", line)
        if m:
            curj = dict(type=m.group(1))
            joints[m.group(2)] = curj
            cur = None
            continue
        if re.match(r"\s*def ", line):
            cur = curj = None
            continue
        if cur is not None:
            s = line.strip()
            if s.startswith("quatd xformOp:orient") or s.startswith("quatf xformOp:orient"):
                cur["orient"] = _vec(s)
            elif "xformOp:translate =" in s:
                cur["translate"] = _vec(s)
            elif "xformOp:scale =" in s:
                cur["scale"] = _vec(s)
            elif s.startswith("point3f[] points"):
                cur["points"] = _arr_of_vec(s)
            elif s.startswith("int[] faceVertexCounts"):
                cur["fvc"] = _arr_int(s)
            elif s.startswith("int[] faceVertexIndices"):
                cur["fvi"] = _arr_int(s)
            elif s.startswith("uniform token purpose"):
                cur["purpose"] = s.split("=")[1].strip().strip('"')
            elif s.startswith("double size"):
                cur["size"] = float(s.split("=")[1])
        if curj is not None:
            for key in ("axis", "body0", "body1", "localPos0", "localPos1", "localRot0", "localRot1"):
                mm = re.search(r"physics:%s = (.*)$" % key, line)
                if mm:
                    v = mm.group(1).strip()
                    if key.startswith("body"):
                        curj[key] = v.strip("<>").split("/")[-1]
                    elif key == "axis":
                        curj[key] = v.strip('"')
                    else:
                        curj[key] = _vec(v)
    return prims, joints


CUBE_TRIS = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
CUBE_V = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float) * 0.5


def prim_geometry(p):
    """vertices (in the prim frame incl. its scale) + triangles."""
    if p["kind"] == "Cube":
        return CUBE_V * p.get("size", 1.0) * p["scale"], CUBE_TRIS.copy()
    V = p["points"] * p["scale"]
    tris, k = [], 0
    for c in p["fvc"]:
        idx = p["fvi"][k:k + c]
        for j in range(1, c - 1):
            tris.append((idx[0], idx[j], idx[j + 1]))
        k += c
    return V, np.array(tris, int)


class CrabModel:
    def __init__(self, path=USD):
        prims, joints = parse_usd(path)
        self.prims, self.joints = prims, joints
        self.rest = {"body": (np.eye(3), np.zeros(3))}
        for n in LINKS[1:]:
            self.rest[n] = (qmat(prims[n]["orient"]), prims[n]["translate"])
        self.geom = {}
        bp = dict(kind="Cube", size=1.0, scale=prims["body"]["scale"])
        self.geom["body"] = prim_geometry(bp)
        for n in LINKS[1:]:
            self.geom[n] = prim_geometry(prims[n])
        # chain for FK
        self.chain = []
        for t in LEG_TAGS:
            for ch, jn in (("Hip", f"{t}_Body_Hip_RevoluteJoint"), ("Femur", f"{t}_Hip_Femur_RevoluteJoint"),
                           ("Tibia", f"{t}_Femur_Tibia_RevoluteJoint"), ("Footpad", f"{t}_Tibia_Footpad_FixedJoint")):
                j = joints[jn]
                par, child = j["body0"], f"{t}_{ch}"
                assert j["body1"] == child, (jn, j["body1"])
                Rp0, pp0 = self.rest[par]
                Rc0, pc0 = self.rest[child]
                Rrel = Rp0.T @ Rc0
                trel = Rp0.T @ (pc0 - pp0)
                if j["type"] == "Fixed":
                    self.chain.append((par, child, None, Rrel, trel, None, None, 1.0))
                else:
                    piv = Rp0.T @ (pc0 + Rc0 @ j["localPos1"] - pp0)
                    ax = Rp0.T @ Rc0 @ qmat(j["localRot1"]) @ np.eye(3)["XYZ".index(j["axis"])]
                    sgn = -1.0 if jn in R_FLIP else 1.0
                    self.chain.append((par, child, jn, Rrel, trel, piv, ax, sgn))
        # tibia distal axis in the tibia frame: toe = footpad origin, knee = tibia pivot (localPos1)
        self.tibia_axis = {}
        for t in LEG_TAGS:
            Rt0, pt0 = self.rest[f"{t}_Tibia"]
            Rf0, pf0 = self.rest[f"{t}_Footpad"]
            toe = Rt0.T @ (pf0 - pt0)
            knee = joints[f"{t}_Femur_Tibia_RevoluteJoint"]["localPos1"]
            u = (knee - toe) / np.linalg.norm(knee - toe)
            self.tibia_axis[t] = (toe, u, float(np.linalg.norm(knee - toe)))

    def fk_body(self, q, jn):
        """q (N, J) joint_pos, jn = joint name list -> dict link -> (R (N,3,3), p (N,3)) in the BODY frame."""
        q = np.asarray(q, np.float64)
        N = len(q)
        P = {"body": (np.broadcast_to(np.eye(3), (N, 3, 3)), np.zeros((N, 3)))}
        for par, child, jname, Rrel, trel, piv, ax, sgn in self.chain:
            Rp, pp = P[par]
            if jname is None:
                Rc = Rp @ Rrel
                pc = pp + np.einsum("nij,j->ni", Rp, trel)
            else:
                a = q[:, jn.index(jname)] * sgn
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]
                Rr = np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]
                Rl = Rr @ Rrel
                tl = piv + np.einsum("nij,j->ni", Rr, trel - piv)
                Rc = Rp @ Rl
                pc = pp + np.einsum("nij,nj->ni", Rp, tl)
            P[child] = (Rc, pc)
        return P

    @staticmethod
    def to_world(P, root_pos, root_quat):
        R0 = qmat_batch(root_quat)
        p0 = np.asarray(root_pos, np.float64)
        return {k: (R0 @ R, p0 + np.einsum("nij,nj->ni", R0, p)) for k, (R, p) in P.items()}

    def tri_soup(self):
        """concatenated local vertices / triangles / per-vertex link id / per-triangle link id."""
        Vs, Ts, vid, tid = [], [], [], []
        off = 0
        for i, n in enumerate(LINKS):
            V, T = self.geom[n]
            Vs.append(V)
            Ts.append(T + off)
            vid.append(np.full(len(V), i))
            tid.append(np.full(len(T), i))
            off += len(V)
        return np.concatenate(Vs), np.concatenate(Ts), np.concatenate(vid), np.concatenate(tid)


if __name__ == "__main__":
    m = CrabModel()
    V, T, vid, tid = m.tri_soup()
    print("links", len(LINKS), "verts", len(V), "tris", len(T))
    for n in LINKS:
        v, t = m.geom[n]
        print(n, len(v), len(t), np.round(v.min(0), 4), np.round(v.max(0), 4))
    print({k: (np.round(v[0], 4), np.round(v[1], 4), round(v[2], 4)) for k, v in m.tibia_axis.items()})
