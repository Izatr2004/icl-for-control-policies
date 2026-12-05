"""State-feedback Push-T oracle using OCBench's Hermite primitive and UR5e IK."""
from functools import lru_cache

import numpy as np
from ocbench.oracles.primitives.primitive import Primitive
from scipy.spatial import cKDTree

from env import footprint as _fp
from shapely.geometry import LineString
from env import SHAPE, TARGET_YAW, footprint


BOUNDARY = np.array([
    [-.1, -.0625], [.1, -.0625], [.1, -.0125], [.025, -.0125],
    [.025, .1375], [-.025, .1375], [-.025, -.0125], [-.1, -.0125],
])
EDGES = np.roll(BOUNDARY, -1, axis=0) - BOUNDARY


def perpendicular(vector):
    return vector[..., [1, 0]] * [-1, 1]


NORMALS = perpendicular(EDGES) / np.linalg.norm(EDGES, axis=1, keepdims=True)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


class PlanarPushModel:
    """Quasi-static force-to-twist model in the T frame, distances in meters."""

    com = np.array([0., .00536])
    friction_radius = .078
    yaw_scale = .085  # Converts angular errors to a linear distance for ranking.
    W_LEN, W_APP, W_TWO = 1.0, 1.0, .004   # multipliers on stroke-length / approach costs; two-stroke bias

    def __init__(self):
        points, face_ids = [], []
        for face, (corner, edge, normal) in enumerate(zip(BOUNDARY, EDGES, NORMALS)):
            length = np.linalg.norm(edge)
            fractions = np.linspace(.011 / length, 1 - .011 / length, max(3, int(length / .009)))
            # Position the center of the 8 mm radius stick outside the block.
            points.extend(corner + fractions[:, None] * edge - .008 * normal)
            face_ids.extend([face] * len(fractions))
        self.points = np.asarray(points)
        self.face = np.asarray(face_ids)
        self.normal = NORMALS[self.face]
        self.tangent = perpendicular(self.normal)
        self.arm_perp = perpendicular(self.points - self.com)
        self.lever = self.arm_perp / self.friction_radius**2

        # Integrate constant body-frame twists analytically for a library of strokes.
        force = self.normal[:, None] + self.tangent[:, None] * np.array([-.52, 0, .52])[None, :, None]
        spin = np.sum(force * self.lever[:, None], axis=-1)
        tip_velocity = force + spin[:, :, None] * self.arm_perp[:, None]
        lengths = np.arange(.0075, .271, .0125)
        duration = lengths / np.linalg.norm(tip_velocity, axis=-1)[:, :, None]
        turn = duration * spin[:, :, None]
        half = turn / 2
        travel = duration * np.sinc(half / np.pi)
        x = travel * (np.cos(half) * force[:, :, 0, None] - np.sin(half) * force[:, :, 1, None])
        y = travel * (np.sin(half) * force[:, :, 0, None] + np.cos(half) * force[:, :, 1, None])
        self.strokes = np.column_stack([x.ravel(), y.ravel(), self.yaw_scale * turn.ravel()])
        self.index = cKDTree(self.strokes)
        self.contacts = np.broadcast_to(np.arange(len(points))[:, None, None], x.shape).ravel()
        self.lengths = np.broadcast_to(lengths, x.shape).ravel()
        self.cosine, self.sine = np.cos(turn.ravel()), np.sin(turn.ravel())

    def plan(self, xy, yaw, frame, tip, goal, penalty):
        """Choose a first contact and subgoal from one- and two-stroke solutions."""
        angle = wrap(TARGET_YAW - yaw)
        displacement = (goal - xy) @ frame + rotation(angle) @ self.com - self.com
        dx = displacement[0] - self.strokes[:, 0]
        dy = displacement[1] - self.strokes[:, 1]
        turns = self.strokes[:, 2] / self.yaw_scale
        remaining = np.column_stack([
            self.cosine * dx + self.sine * dy, -self.sine * dx + self.cosine * dy,
            self.yaw_scale * wrap(angle - turns),
        ])
        gap, second = self.index.query(remaining)
        approach = np.linalg.norm((tip[:2] - xy) @ frame - self.points, axis=1)[self.contacts]
        transfer = np.linalg.norm(self.points[self.contacts[second]] - self.points[self.contacts], axis=1)
        two = gap + self.W_LEN * .033 * (self.lengths + self.lengths[second]) + self.W_APP * .027 * (approach + transfer) + self.W_TWO
        one = np.linalg.norm(remaining, axis=1) + self.W_LEN * .031 * self.lengths + self.W_APP * .025 * approach
        centers = (self.strokes[:, :2] + self.com) @ frame.T + xy
        cost = np.minimum(one, two) + .035 * penalty[self.contacts]
        cost += 3 * (np.maximum(centers[:, 0] - .67, 0) + np.maximum(.19 - centers[:, 0], 0))
        index = np.argmin(cost)
        contact = self.contacts[index]
        if one[index] <= cost[index] + .001:
            return contact, goal, TARGET_YAW
        subyaw = wrap(yaw + turns[index])
        return contact, centers[index] - rotation(subyaw) @ self.com, subyaw

    def correction(self, translation, angle):
        """Project the requested pose correction onto each contact's admissible force."""
        error = translation + rotation(angle) @ self.com - self.com
        half = .4 * angle
        if abs(half) > 1e-5:
            error = rotation(-half) @ error * (half / np.sin(half))
        w2 = self.yaw_scale**2
        gain = w2 * (angle - self.lever @ error) / (1 + w2 * np.sum(self.lever**2, axis=1))
        force = error + gain[:, None] * self.lever
        normal = np.sum(force * self.normal, axis=1)
        tangent = np.sum(force * self.tangent, axis=1)
        ratio = np.clip(tangent / np.maximum(normal, 1e-8), -.42, .42)
        direction = self.normal + ratio[:, None] * self.tangent
        spin = np.sum(self.lever * direction, axis=1)
        magnitude = (direction @ error + w2 * spin * angle) / (np.sum(direction**2, axis=1) + w2 * spin**2)
        magnitude = np.maximum(magnitude, 0)
        shift, turn = direction * magnitude[:, None], spin * magnitude
        residual = np.sqrt(np.sum((shift - error)**2, axis=1) + w2 * (angle - turn)**2)
        distance = np.hypot(np.linalg.norm(error), self.yaw_scale * angle)
        return shift, turn, residual, distance


@lru_cache(maxsize=1)
def planar_model():
    # Each episode gets its own controller state and shares the read-only stroke library.
    return PlanarPushModel()


class FeedbackPushT(Primitive):
    LOW_ROUTE, CLEAR, LIFT_Z, TRAVEL_Z = False, .012, .087, .064
    MIN_DUR, APPROACH_V, PUSH_GAIN, PUSH_MAX = .065, 1.6, .65, .041
    TRAVEL_TOL, LOWER_TOL, STALL_STEPS = .019, .007, 12
    COAST_GATE, COAST_THRESH, COAST_LEAD = .65, .925, 2.7
    NEAR = .024
    SKIP_NEAR = 0.
    ENTRY_OFF, SAFE_OV = .012, 2.0
    PENALIZE_UNREACH = False
    def __init__(self, env, seed):
        super().__init__(env)
        rng = np.random.default_rng(seed)
        self.bend = rng.uniform(-.025, .025)
        self.wrist_yaw = rng.uniform(-.25, .25)
        self.height = rng.uniform(.016, .020)
        self.speed_scale = rng.uniform(.90, 1.10)
        self.model = planar_model()
        self.penalty = np.zeros(len(self.model.points))
        self.stage = "pick"
        self.contact = None
        self.subgoal, self.subyaw = env.goal_xy, TARGET_YAW
        self.plans = 0
        self.phase_steps = 0
        self.losses = []
        self.previous_pose = None
        self.previous_push_pose = None
        self.push_direction = np.zeros(2)
        self.withdraw_position = None
        self.settle_steps = 0
        self.transit_stage = None

    def _contact_scores(self, xy, yaw, frame, tip):
        model = self.model
        self.shift, self.turn, residual, distance = model.correction(
            (self.subgoal - xy) @ frame, wrap(self.subyaw - yaw))
        tip_distance = np.linalg.norm(model.points - (tip[:2] - xy) @ frame, axis=1)
        score = residual + distance * (.5 * tip_distance + self.penalty)
        if self.stage == "push":
            same_side = (model.face == model.face[self.contact]) & (tip_distance < .033)
            score += .12 * distance * ~same_side
        positions = model.points @ frame.T + xy
        score += .4 * ((positions[:, 0] > .72) | (positions[:, 0] < .13))
        return distance, score, tip_distance

    def _choose_plan(self, xy, yaw, frame, tip):
        model, goal = self.model, self._env.goal_xy
        if np.hypot(np.linalg.norm(goal - xy), model.yaw_scale * wrap(TARGET_YAW - yaw)) < self.NEAR:
            self.subgoal, self.subyaw = goal, TARGET_YAW
            _, score, _ = self._contact_scores(xy, yaw, frame, tip)
            self.contact = score.argmin()
        else:
            self.contact, self.subgoal, self.subyaw = model.plan(xy, yaw, frame, tip, goal, self.penalty)
        self.stage = "lift"
        if self.SKIP_NEAR:
            point = xy + model.points[self.contact] @ frame.T
            if np.linalg.norm(tip[:2] - point) < self.SKIP_NEAR and tip[2] < self.height + .01:
                self.stage = "push"
        self.plans += 1
        self.phase_steps = 0
        self.transit_stage = None
        self.lift_start = tip.copy()
        self.tracking_bias = np.zeros(2)
        self.side_bias = 0.

    def _approach(self, target, info):
        if self.transit_stage != self.stage:
            self.transit_stage = self.stage
            tip = self._env.tip
            offset = target - tip
            middle = (target + tip) * .5 + self.bend * np.array([-offset[1], offset[0], 0.])
            duration = max(self.MIN_DUR, np.linalg.norm(offset) / self.APPROACH_V) * self.speed_scale
            poses = {k: self.to_pose(v, self.wrist_yaw) for k, v in
                     (("start", tip), ("mid", middle), ("finish", target))}
            self._smooth_plan_stop_names = ("start", "finish")
            self.reset_plan(info, dict(start=0., mid=duration / 2, finish=duration), poses, dict.fromkeys(poses, .8))
            self._gates = []
            self._plan_time = .10  # Lead compensates arm tracking lag.
        waypoint = self.current_plan_action(info)[:3]
        return self._env.joint_position_action(target if self._done else waypoint, self.wrist_yaw, .8)

    def _coasting_into_goal(self, xy, yaw):
        if self.previous_pose is None or self.stage != "push" or self._env.overlap <= self.COAST_GATE:
            return False
        delta = xy - self.previous_pose[:2]
        turn = wrap(yaw - self.previous_pose[2])
        if np.hypot(np.linalg.norm(delta), .08 * turn) <= .0004:
            return False
        projected = footprint(xy + self.COAST_LEAD * delta, yaw + self.COAST_LEAD * turn)
        return projected.intersection(self._env.goal_shape).area / SHAPE.area > self.COAST_THRESH

    def _push(self, xy, yaw, frame, tip, point, direction, length):
        if self.phase_steps == 0 or self.previous_push_pose is None:
            self.previous_push_pose = np.r_[xy, yaw]
        delta = xy - self.previous_push_pose[:2]
        turn = wrap(yaw - self.previous_push_pose[2])
        self.previous_push_pose = np.r_[xy, yaw]
        target = point + direction * np.clip(self.PUSH_GAIN * length, .0025, self.PUSH_MAX * self.speed_scale)
        self.tracking_bias = np.clip(.90 * self.tracking_bias + .10 * (target - tip[:2]), -.008, .008)
        contact = self.contact
        progress = np.linalg.norm(self.shift[contact])
        if progress > .001:
            push = self.shift[contact] @ frame.T / progress
            tangent = self.model.tangent[contact] @ frame.T
            along = delta @ push
            if self.phase_steps > 1 and along > .0005:
                # Correct the lever arm from observed vs requested rotation per meter.
                response = tangent[0] * push[1] - tangent[1] * push[0]
                correction = (self.turn[contact] / progress - turn / along) * self.model.friction_radius**2 / response
                self.side_bias = np.clip(.76 * self.side_bias + .24 * correction, -.014, .014)
            target += self.side_bias * tangent - 2 * (delta - along * push)
        target += self.tracking_bias - 1.5 * (delta + turn * perpendicular(point - xy))
        return self._env.joint_position_action(np.r_[target, self.height], self.wrist_yaw, .8)

    def act(self, obs, info):
        env, model = self._env, self.model
        xy, yaw = env.block_pose
        frame, tip = rotation(yaw), env.tip
        self.phase_steps += 1
        self.penalty *= .965
        withdraw = self.settle_steps > 0 or info["success"] or self._coasting_into_goal(xy, yaw)
        self.previous_pose = np.r_[xy, yaw]
        if withdraw:
            if self.stage != "withdraw":
                self.settle_steps = 6
                self.withdraw_position = np.r_[tip[:2] - .012 * self.push_direction, .075]
            self.stage = "withdraw"
            self.settle_steps = max(0, self.settle_steps - 1)
            return env.joint_position_action(self.withdraw_position, self.wrist_yaw, .8)
        if self.stage == "withdraw":
            self.stage = "pick"
            self.withdraw_position = None

        waypoint_error = np.hypot(np.linalg.norm(xy - self.subgoal), model.yaw_scale * wrap(self.subyaw - yaw))
        if self.stage == "push" and np.linalg.norm(self.subgoal - env.goal_xy) > .001 and waypoint_error < .017:
            self.stage = "pick"
        new_plan = self.stage == "pick"
        if new_plan:
            self._choose_plan(xy, yaw, frame, tip)
        loss, score, distance = self._contact_scores(xy, yaw, frame, tip)
        self.losses.append(loss)
        if self.stage == "push":
            nearby = (model.face == model.face[self.contact]) & (distance < .036)
            index = np.argmin(np.where(nearby, score + 7 * loss * distance, np.inf))
            stalled = self.phase_steps > self.STALL_STEPS and min(self.losses[-6:]) >= self.losses[-self.STALL_STEPS] - .0007
            if stalled or not nearby.any() or (self.phase_steps >= 7 and score[index] > score.min() + .32 * loss):
                if stalled or (self.PENALIZE_UNREACH and not nearby.any()):
                    self.penalty[np.linalg.norm(model.points - model.points[self.contact], axis=1) < .060] += .4
                self.stage = "pick"
                self._choose_plan(xy, yaw, frame, tip)
                self._contact_scores(xy, yaw, frame, tip)
                new_plan = True
            else:
                self.contact = index

        i = self.contact
        point = xy + model.points[i] @ frame.T
        move = (self.shift[i] + self.turn[i] * model.arm_perp[i]) @ frame.T
        length = np.linalg.norm(move)
        self.push_direction = move / max(length, 1e-8)
        entry = point - self.ENTRY_OFF * (model.normal[i] @ frame.T)
        self.stroke_waypoints = np.array([entry, point, point + move])
        if new_plan:
            # Traces store the displacement of the T frame origin, not its COM.
            turn = self.turn[i]
            half = turn / 2
            com_motion = np.sinc(half / np.pi) * (rotation(half) @ self.shift[i])
            origin_motion = com_motion + model.com - rotation(turn) @ model.com
            self.predicted_motion = np.r_[origin_motion @ frame.T, turn]
        if self.stage == "lift":
            if self.LOW_ROUTE and self.phase_steps == 1:
                path = LineString([tuple(tip[:2]), tuple(entry)])
                self.low = path.distance(_fp(xy, yaw)) > self.CLEAR and self._env.overlap < self.SAFE_OV
            else:
                self.low = getattr(self, "low", False) if self.phase_steps > 1 else False
            if not self.low and tip[2] <= self.LIFT_Z - .032 and (np.linalg.norm(point - tip[:2]) >= .024 or tip[2] >= .043):
                return self._approach(np.r_[self.lift_start[:2], self.LIFT_Z], info)
            self.stage = "travel"
        if self.stage == "travel":
            z = self.height if self.low else self.TRAVEL_Z
            if np.linalg.norm(tip[:2] - entry) >= self.TRAVEL_TOL and self.phase_steps < 40:
                return self._approach(np.r_[entry, z], info)
            self.stage = "lower"
        if self.stage == "lower":
            if tip[2] >= self.height + self.LOWER_TOL and self.phase_steps < 50:
                return self._approach(np.r_[entry, self.height], info)
            self.stage = "push"
            self.phase_steps = 0
        return self._push(xy, yaw, frame, tip, point, self.push_direction, length)


# ---- Recommended settings (Jimmy, 2026-12-02); defaults above reproduce Izat's controller exactly ----
class LowStall(FeedbackPushT):
    """Travel at push height when the path clears the T; replan after 9 stalled steps (Izat: 12)."""
    LOW_ROUTE, STALL_STEPS = True, 9


class Robust(LowStall):
    """LowStall + two fixes for 15 s failures:
    - penalize a contact the stick cannot reach (Izat's controller only penalizes stalled pushes, so an unreachable
      contact at the edge of the arm's workspace can be re-chosen ~30 times in a row, a livelock);
    - after the first success, reposition carefully (always lift, travel at 8.5 cm, finish the sideways move before
      lowering, half speed), because repositioning near the goal can clip the 4 cm tall T and knock it off."""
    PENALIZE_UNREACH = True
    CAREFUL = dict(LOW_ROUTE=False, TRAVEL_Z=.085, LIFT_Z=.10, TRAVEL_TOL=.008, APPROACH_V=.8)

    def act(self, obs, info):
        if info["success"] and not getattr(self, "_careful", False):
            self._careful = True
            for k, v in self.CAREFUL.items():
                setattr(self, k, v)
        return super().act(obs, info)
