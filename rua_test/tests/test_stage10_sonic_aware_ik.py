"""SONIC single-arm IK and the pelvis heading change before FK trim."""
from contextlib import nullcontext
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rua_test.core.kinematics_ik import G1KinematicsIK
from rua_test.skills.manipulation import _waypoint_rotation, compute_pregrasp_pose
from rua_test.tests.test_stage2_geometry_and_preshape import CASES, HOME, TABLE
from rua_test.tests.test_stage9_visual_walk_and_squat import bottle, skills


class TestSonicIK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ik = G1KinematicsIK()

    def test_active_limits_with_and_without_config(self):
        k = self.ik
        legacy = {key: value for key, value in k.safety.items() if not key.startswith("ik_")}
        for safety in (k.safety, legacy):
            with patch.object(k, "safety", safety):
                for side, wrists in (("left", [20, 21]), ("right", [27, 28])):
                    for upper in (False, True):
                        with self.subTest(side=side, upper=upper, legacy=safety is legacy):
                            # One evaluation exposes seed clipping at each bound.
                            seed = HOME.copy()
                            limits = k.body_jnt_max if upper else k.body_jnt_min
                            joints = [12, 14, *wrists]
                            seed[joints] = limits[joints]
                            result = k.solve_arm_ik(side, [.38, 0., .02], seed,
                                                    allow_waist=True, max_iters=1)
                            q = np.r_[seed[:12], result["upper_body_mj17"]]
                            np.testing.assert_allclose(q[[12, 14]], [.45, .18] if upper else [-.45, -.12])
                            np.testing.assert_allclose(q[wrists], limits[wrists] + (-.04 if upper else .04))

    def test_config_intersects_mjcf(self):
        k = self.ik
        with patch.dict(k.safety, ik_waist_yaw_limits_rad=[-3., .2],
                        ik_waist_pitch_limits_rad=[-.08, .6], ik_waist_pitch_reg=.08,
                        ik_waist_yaw_reg=.03, ik_wrist_limit_margin_rad=.06):
            lo, hi, reg = k._arm_bounds()
            np.testing.assert_allclose(lo[[12, 14]], [k.body_jnt_min[12], -.08])
            np.testing.assert_allclose(hi[[12, 14]], [.2, k.body_jnt_max[14]])
            np.testing.assert_allclose(reg[[12, 14]], [.03, .08])
            self.assertAlmostEqual(hi[27], k.body_jnt_max[27] - .06)
        with patch.dict(k.safety, ik_wrist_limit_margin_rad=2.):
            with self.assertRaises(ValueError):
                k.solve_arm_ik("left", [.38, .16, .02], HOME)

    def test_far_side_grasps_rejected(self):
        for side, y in (("left", .16), ("right", -.16)):
            for x in (.48, .50):
                with self.subTest(side=side, x=x):
                    target = [x, y, .022]
                    result = self.ik.solve_arm_ik(side, target, HOME, allow_waist=True,
                                                  palm_mode="side_envelope", target_rot=np.eye(3))
                    self.assertEqual(result["clamped_xyz"], target)
                    self.assertFalse(result["ok"], result)
                    self.assertEqual(result["error"], "Unreachable position or orientation")

    def test_tabletop_paths_in_approach_range(self):
        for name, side, code, extent in CASES:
            table = TABLE + (.065 if code == "p6" else 0.)
            for x in (.34, .38, .42):
                with self.subTest(name=name, code=code, x=x):
                    center = [x, .16 if side == "left" else -.16, table + extent[2] / 2]
                    obj = dict(center_xyz_m=center, extent_xyz_m=extent, table_z_m=table)
                    plan = compute_pregrasp_pose(side, obj, code, dict(safety=self.ik.safety))
                    seed = HOME.copy()
                    for key in ("pre_grasp_xyz", "grasp_xyz", "lift_xyz"):
                        result = self.ik.solve_arm_ik(
                            side, plan[key], seed, allow_waist=True, palm_mode=plan["palm_mode"],
                            target_rot=_waypoint_rotation(plan, key), min_z_pelvis=plan["min_z_pelvis"])
                        self.assertTrue(result["ok"], (key, result))
                        self.assertEqual(result["clamped_xyz"], plan[key])
                        seed[12:] = result["upper_body_mj17"]
                        self.assertTrue(-.45 <= seed[12] <= .45)
                        self.assertTrue(-.12 <= seed[14] <= .18)


class TestApproachYaw(unittest.TestCase):
    def test_trim_uses_current_heading_only_after_live_relocalization(self):
        for initial, current, live, expected in (
            (0., .005, True, None), (0., -.003, True, None),
            (0., .15, True, .15), (0., -.151, True, None),
            (.3, .24, True, -.06), (math.pi - .02, -math.pi + .03, True, .05),
            (0., .08, False, None), (None, None, True, None),
        ):
            with self.subTest(initial=initial, current=current, live=live):
                d = skills()
                state = d._state.return_value
                if not live:
                    state.pop("index")
                if initial is None:
                    state.pop("yaw_rel_init_rad")
                else:
                    state["yaw_rel_init_rad"] = initial
                d._palm = Mock(return_value=(np.array([.24, .25, .06]), np.eye(3)))
                d._open_hand = d._pre_shape = d._wait_settled = Mock(return_value=dict(ok=True))
                d._locate_at_pregrasp = Mock(return_value=dict(ok=True, object_3d=bottle()))
                d._validate_relocalized_plan = Mock(return_value=None)
                d.kin = Mock()
                d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
                def trim(side, goal, *args, **kwargs):
                    d._palm.return_value = (np.array(goal, float), np.eye(3))
                    return dict(ok=True)

                d._fk_trim = Mock(side_effect=trim)
                d.hands = Mock()
                d._hand_call = Mock(return_value=dict(ok=False, error="Stop after trim"))

                def move(side, xyz, **kwargs):
                    if d.move_arm.call_count == 3 and current is not None:
                        state["yaw_rel_init_rad"] = current
                    return dict(ok=True)

                d.move_arm = Mock(side_effect=move)
                result = d.pick_object("left", bottle(.40), enable_relocalize=True,
                                       enable_fk_trim=True, enable_wrist_align=False)
                self.assertEqual(result.get("failed_stage"), "close", result)
                approach = next(s["result"] for s in result["stages"] if s["stage"] == "approach")
                xyz = result["relocalize"]["updated_grasp_xyz"]
                np.testing.assert_allclose(d.move_arm.call_args.kwargs["xyz"], xyz)
                if expected is None:
                    self.assertNotIn("approach_yaw_comp_deg", approach)
                else:
                    self.assertEqual(approach["approach_yaw_comp_deg"], round(math.degrees(expected), 3))
                x, y, z = xyz
                c, s = math.cos(expected or 0.), math.sin(expected or 0.)
                np.testing.assert_allclose(d._fk_trim.call_args.args[1], [c*x + s*y, c*y - s*x, z])
