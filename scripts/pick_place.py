"""Smooth continuous scripted strawberry pick-and-place using IsaacLab scene state."""

from __future__ import annotations

import random

import torch
from isaaclab.utils.math import quat_apply

MOTION_TIME_SCALE = 1.0


def _quintic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


class StrawberryPickPlace:
    """Move the gripper through continuous flowing arcs with joint-position actions."""

    def __init__(self, env, *, enable_variation: bool = True):
        self.robot = env.scene["robot"]
        self.body = self.robot.body_names.index("gripper")
        self.fruit = env.scene["strawberry"]
        self.bowl = env.scene.cfg.red_bowl
        self.origin = env.scene.env_origins[0]
        self.up = self.origin.new_tensor([0.0, 0.0, 1.0])
        self.tool_offset = self.origin.new_tensor([0.015, 0.0, -0.105])
        self.damping = torch.eye(4, device=env.device) * 0.012**2
        self.slots = self.origin.new_tensor(env.cfg.events.randomize_object_slots.params["slot_centers_xy"])
        self.home = self.robot.data.default_joint_pos.clone()
        self.step_dt = float(env.step_dt)
        self.enable_variation = enable_variation

    def _ee_pos(self) -> torch.Tensor:
        data = self.robot.data
        quat = data.body_link_quat_w[0, self.body]
        return data.body_link_pos_w[0, self.body] + quat_apply(quat, self.tool_offset)

    def _current_tilt(self) -> float:
        data = self.robot.data
        quat = data.body_link_quat_w[0, self.body]
        axis = quat_apply(quat, self.up)
        radial = self._ee_pos() - data.root_pos_w[0]
        radial[2] = 0.0
        if float(radial.norm()) < 1e-4:
            return 0.0
        radial_dir = torch.nn.functional.normalize(radial, dim=0)
        return float(torch.clamp(-torch.dot(axis, radial_dir), 0.0, 0.8))

    def action(self, target: torch.Tensor, jaw: float, tilt_amount: float) -> tuple[torch.Tensor, float]:
        data = self.robot.data
        quat = data.body_link_quat_w[0, self.body]
        link = data.body_link_pos_w[0, self.body]
        offset = quat_apply(quat, self.tool_offset)
        error = target - (link + offset)
        axis = quat_apply(quat, self.up)
        radial = target - data.root_pos_w[0]
        radial[2] = 0.0
        desired_axis = self.up - tilt_amount * torch.nn.functional.normalize(radial, dim=0)
        tilt = torch.linalg.cross(axis, desired_axis)
        # Shoulder pan sets the approach direction while wrist roll stays at Home.
        jacobian = self.robot.root_physx_view.get_jacobians()[0, self.body - 1, :, :4]
        angular = jacobian[3:]
        linear = jacobian[:3] + torch.linalg.cross(angular.T, offset.expand(4, 3)).T
        matrix = torch.cat((linear, 0.10 * angular[:2]))
        residual = torch.cat((error, 0.10 * tilt[:2]))
        delta = torch.linalg.solve(matrix.T @ matrix + self.damping, matrix.T @ residual)
        limits = data.soft_joint_pos_limits[0, :4]
        delta = delta * (0.085 / delta.abs().max().clamp(min=0.085))
        positions = (data.joint_pos[0, :4] + delta).clamp(limits[:, 0], limits[:, 1])
        return torch.cat((positions, self.home[0, 4:5], positions.new_tensor([jaw]))).unsqueeze(0), float(error.norm())

    def move_glide(
        self,
        phase: str,
        target: torch.Tensor,
        jaw: float,
        duration_s: float,
        tilt: float,
        *,
        early_tol: float | None = None,
        settle_tol: float | None = None,
        max_settle_steps: int = 36,
    ):
        """Move smoothly across the full duration with continuous tilt/jaw blending and zero dead pause."""
        steps = max(2, round(duration_s / max(self.speed_scale, 0.5) * MOTION_TIME_SCALE / self.step_dt))
        start = self._ee_pos()
        start_tilt = self._current_tilt()
        start_jaw = float(self.command[0, 5])
        error = 0.0

        for step in range(1, steps + 1):
            blend = _quintic(step / steps)
            waypoint = start.lerp(target, blend)
            cur_tilt = start_tilt + (tilt - start_tilt) * blend
            cur_jaw = start_jaw + (jaw - start_jaw) * blend
            command, error = self.action(waypoint, cur_jaw, cur_tilt)
            command[0, 5] = cur_jaw
            self.command = self.command.lerp(command, 0.58)
            yield phase, self.command
            if early_tol is not None and step >= round(steps * 0.55) and error < early_tol:
                return error

        if settle_tol is not None and error > settle_tol:
            for _ in range(max_settle_steps):
                command, error = self.action(target, jaw, tilt)
                command[0, 5] = jaw
                self.command = self.command.lerp(command, 0.58)
                yield phase, self.command
                if error < settle_tol:
                    break
        return error

    def joint_move(self, phase: str, target: torch.Tensor, duration_s: float):
        steps = max(1, round(duration_s / max(self.speed_scale, 0.5) * MOTION_TIME_SCALE / self.step_dt))
        start = self.command.clone()
        for step in range(1, steps + 1):
            self.command = start.lerp(target, _quintic(step / steps))
            yield phase, self.command

    def prepare_grasp(self) -> torch.Tensor:
        self.speed_scale = random.uniform(0.92, 1.08) if self.enable_variation else 1.0
        self.height_jitter = random.uniform(-0.006, 0.010) if self.enable_variation else 0.0
        grasp = self.fruit.data.root_pos_w[0].clone()
        self.initial_height = float(grasp[2])
        self.slot = int(torch.linalg.vector_norm(self.slots - (grasp - self.origin)[:2], dim=1).argmin())
        # Slight upward offset centers the gripper pads on the middle of the strawberry and avoids table clipping.
        grasp = grasp + self.up * 0.006
        return grasp

    def grasp(self, grasp: torch.Tensor, *, retry: bool = False) -> bool:
        across_arm = self.slot == 2
        elevated = grasp + self.up * ((0.105 if across_arm else 0.075) + self.height_jitter)
        lift = grasp + self.up * (0.090 + self.height_jitter)
        jaw = 0.85 if across_arm else 0.72
        close_jaw = -0.15
        if retry:
            jaw = 0.95
            grasp = grasp + grasp.new_tensor([-0.015, 0.0, 0.0])
        elif across_arm:
            grasp = grasp + grasp.new_tensor([0.0, -0.018, 0.0])

        # Faster flowing approach -> vertical descend -> gentle firm pinch (no mesh crushing!).
        yield from self.move_glide(
            "approach", elevated, jaw, 0.78, 0.0 if across_arm else 0.27, early_tol=0.018, settle_tol=0.009
        )
        error = yield from self.move_glide(
            "descend", grasp, jaw, 0.46, 0.0, settle_tol=0.004, max_settle_steps=38
        )
        if across_arm and error > 0.018:
            return False
        yield from self.move_glide("close", grasp, close_jaw, 0.28, 0.0)
        yield from self.move_glide("lift", lift, close_jaw, 0.58, 0.45, early_tol=0.015, settle_tol=0.008)
        return self.lifted()

    def place(self) -> None:
        bowl = self.origin + self.origin.new_tensor(self.bowl.init_state.pos)
        transfer = bowl + self.up * (0.120 + self.height_jitter)
        release = bowl + self.up * (0.062 + 0.5 * self.height_jitter)
        close_jaw = -0.15
        # Smooth carry (gentler peak speed to prevent slip) -> lower -> release -> retreat.
        yield from self.move_glide("carry", transfer, close_jaw, 1.02, 0.55, early_tol=0.015, settle_tol=0.008)
        yield from self.move_glide("lower", release, close_jaw, 0.58, 0.55, settle_tol=0.005, max_settle_steps=40)
        opened = self.command.clone()
        opened[0, 5] = 0.90
        yield from self.joint_move("release", opened, 0.26)
        for _ in range(10):
            yield "release", opened
        yield from self.move_glide("retreat", transfer, 0.90, 0.30, 0.55)

    def episode_actions(self):
        self.command = self.robot.data.joint_pos.clone()
        self.command[0, 4] = self.home[0, 4]
        self.outcome = "missed_grasp"
        self.retried = False
        grasp = self.prepare_grasp()
        lifted = yield from self.grasp(grasp)
        if not lifted and self.slot == 2:
            self.retried = True
            lifted = yield from self.grasp(self.fruit.data.root_pos_w[0].clone(), retry=True)
        if lifted:
            yield from self.place()
            self.outcome = "missed_bowl"

        yield from self.joint_move("home", self.home, 0.98)
        for _ in range(150):
            yield "home", self.home
            if self.at_home():
                break
        if not self.at_home():
            self.outcome = "missed_home"
        elif self.outcome == "missed_bowl" and self.placed():
            self.outcome = "success"

    def at_home(self) -> bool:
        joints = self.robot.data.joint_pos
        return bool(
            (joints[:, :5] - self.home[:, :5]).abs().max() < 0.025
            and (joints[:, 5] - self.home[:, 5]).abs().max() < 0.14
        )

    def lifted(self) -> bool:
        return float(self.fruit.data.root_pos_w[0, 2]) > self.initial_height + 0.045

    def placed(self) -> bool:
        pos = self.fruit.data.root_pos_w[0] - self.origin
        center = pos.new_tensor(self.bowl.init_state.pos)
        return bool(
            (pos[:2] - center[:2]).norm() < 0.035
            and center[2] - 0.005 < pos[2] < center[2] + 0.05
            and self.fruit.data.root_lin_vel_w[0].norm() < 0.035
        )
