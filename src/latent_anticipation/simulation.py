"""MuJoCo-side kinematic binding for an externally supplied SO-101 scene."""
import torch

from .robotics import ik_step


class ArmKinematics:
    """Ordered five hinge joints and a tool site. Gripper actuation is separate."""

    def __init__(self, model, joint_names, site_name):
        import mujoco
        if len(set(joint_names)) != 5 or len(joint_names) != 5:
            raise ValueError("expected five distinct SO-101 arm joint names")
        joints = [model.joint(name) for name in joint_names]
        if any(j.type.item() != mujoco.mjtJoint.mjJNT_HINGE or not j.limited.item() for j in joints):
            raise ValueError("expert requires limited hinge joints")
        self.model = model
        self.site = model.site(site_name).id
        self.qpos = [j.qposadr.item() for j in joints]
        self.dofs = [j.dofadr.item() for j in joints]
        self.limits = torch.stack([torch.from_numpy(j.range.copy()) for j in joints])

    def position_command(self, data, target_xyz):
        """Use current forward kinematics; return five bounded joint targets in radians."""
        import mujoco
        import numpy as np
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, data, jac, None, self.site)
        q = torch.from_numpy(data.qpos[self.qpos])
        error = torch.as_tensor(target_xyz, dtype=q.dtype) - torch.from_numpy(data.site_xpos[self.site])
        return ik_step(q, torch.from_numpy(jac[:, self.dofs]), error,
                       self.limits[:, 0], self.limits[:, 1])
