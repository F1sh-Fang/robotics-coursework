"""自动化测试套件：校徽字符几何、毛笔下压进给、局部时间律、运动学与动力学校验。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from writing.generation import create_parser, export_trajectory
from writing.geometry import ArcCurve, HERE, build_geometry, make_layout
from writing.kinematics import R_HOLD, forward_tip
from writing import logo_extractor
from writing.logo_extractor import brush_pressure_profile, get_logo_character_strokes
from writing.timing import DT, LocalTimeLaw, MotionLimits, numerical_derivatives, plan_trajectory, required_stretch


class LogoGeometryTests(unittest.TestCase):
    """测试第一层无时间几何路径、字框排版与笔画下压深度特性。"""

    def test_stroke_cache_rebuilds_when_source_changes_without_version_bump(self):
        entry = {'medians': [[[0., 0.], [1., 1.]]], 'thickness': [[.1, .2]], 'stroke_metas': []}
        for cached_fingerprint in (None, 'old-source', 'current-source'):
            with self.subTest(cached_fingerprint=cached_fingerprint), tempfile.TemporaryDirectory() as directory:
                cache = Path(directory) / 'strokes.json'
                data = {'_version': logo_extractor.STROKES_VERSION, '哈': entry}
                if cached_fingerprint is not None:
                    data['_source_fingerprint'] = cached_fingerprint
                cache.write_text(json.dumps(data), encoding='utf-8')
                fresh = {'哈': {**entry, 'thickness': [[.05, .10]]}}
                with patch.object(logo_extractor, 'STROKES_JSON', cache), \
                     patch.object(logo_extractor, 'strokes_source_fingerprint', return_value='current-source'), \
                     patch.object(logo_extractor, 'build_logo_strokes', return_value=fresh) as rebuild:
                    _, pressure, _ = get_logo_character_strokes('哈')
                    if cached_fingerprint == 'current-source':
                        rebuild.assert_not_called()
                        np.testing.assert_allclose(pressure[0], [.1, .2])
                    else:
                        rebuild.assert_called_once_with()
                        np.testing.assert_allclose(pressure[0], [.05, .10])

    def test_cli_help(self):
        """测试 CLI 命令行帮助信息是否正常输出，且包含关键参数。"""
        result = subprocess.run([sys.executable, '-B', str(HERE / 'GenerateWritingTrajectory.py'), '--help'],
                                capture_output=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn(b'--brush-depth', result.stdout)

    def test_ha_gong_da_strokes_and_layout(self):
        """测试哈工大三字 15 笔画分解、动作阶段生成与三维工作空间边界约束。"""
        g = build_geometry()
        # 哈工大书法规范共 15 笔：哈 (9) + 工 (3) + 大 (3)
        self.assertEqual(len(g['strokes']), 15)
        self.assertEqual(len(g['cells']), 3)
        self.assertAlmostEqual(g['brush_depth_mm'], 1.0)

        phases = [s['phase'] for s in g['segments']]
        self.assertEqual(phases.count('DESCEND'), 13)
        self.assertEqual(phases.count('LIFT'), 13)
        self.assertLessEqual(phases.count('TRANSFER'), 12)
        self.assertGreaterEqual(phases.count('TRANSFER'), 10)

        for segment in g['segments']:
            curve = ArcCurve(segment['curve'])
            points = curve.at(np.linspace(0., curve.length, 101))
            self.assertTrue(np.all(points[:, 0] >= 450 - 1e-8))
            self.assertTrue(np.all(points[:, 0] <= 500 + 1e-8))
            self.assertTrue(np.all(points[:, 1] >= 50 - 1e-8))
            self.assertTrue(np.all(points[:, 1] <= 150 + 1e-8))
            if segment['phase'] in ('LIFT', 'DESCEND'):
                np.testing.assert_allclose(points[:, :2], np.tile(points[0, :2], (len(points), 1)), atol=1e-10)
            if segment['phase'] == 'DRAW':
                self.assertTrue(np.all(points[:, 2] >= 419.0 - 1e-6))
                self.assertTrue(np.all(points[:, 2] <= 420.0 + 1e-6))

    def test_gong_keeps_shallow_contact_between_strokes(self):
        """两折保持接触连写，第二折不抬至空中，兼容重复工字。"""
        for text in ('工', '哈工大', '工工'):
            with self.subTest(text=text):
                g = build_geometry(text=text, lift=10.)
                for cell in g['cells']:
                    if cell['character'] != '工':
                        continue
                    strokes = [s for s in g['strokes'] if s['character_index'] == cell['character_index']]
                    runs = [[seg for seg in g['segments'] if seg['stroke_id'] == stroke['stroke_id']
                             and seg['phase'] != 'TRANSFER'] for stroke in strokes]
                    self.assertEqual(runs[0][0]['phase'], 'DESCEND')
                    self.assertTrue(all(s['phase'] == 'DRAW' for s in runs[0][1:]))
                    self.assertTrue(all(s['phase'] == 'DRAW' for s in runs[1]))
                    self.assertTrue(all(s['phase'] == 'DRAW' for s in runs[2][:-1]))
                    self.assertEqual(runs[2][-1]['phase'], 'LIFT')
                    self.assertTrue(all(s['phase'] == 'DRAW' for s in runs[2][1:-1]))
                    np.testing.assert_allclose(runs[1][-1]['end_tip_mm'], runs[2][0]['start_tip_mm'], atol=1e-9)
                    self.assertLess(runs[1][-1]['end_tip_mm'][2], g['tip_plane_z_mm'])
                    for run in runs[1:]:
                        self.assertTrue(all(seg['phase'] not in ('LIFT', 'DESCEND', 'TRANSFER') for seg in run[:-1]))
                    segments = [s for s in g['segments'] if s['character_index'] == cell['character_index']]
                    for before, after in zip(segments, segments[1:]):
                        np.testing.assert_allclose(before['end_tip_mm'], after['start_tip_mm'], atol=1e-9)

    def test_character_scale_and_local_brush_pressure(self):
        g = build_geometry(brush_depth=5.)
        clouds = {char: np.vstack([s['source_polyline_mm'] for s in g['strokes']
                                  if s['character'] == char]) for char in '哈工大'}
        spans = {char: np.ptp(points[:, :2], axis=0).max() for char, points in clouds.items()}
        self.assertAlmostEqual(spans['工'] / spans['哈'], .70, delta=.002)
        self.assertAlmostEqual(spans['工'] / spans['大'], .70, delta=.002)
        pts = np.column_stack([np.linspace(0, 100, 101), np.zeros(101)])
        base = np.full(101, .4)
        pressure = brush_pressure_profile('右合中横', pts, base)
        self.assertAlmostEqual(pressure[50] - base[50], .08)
        for name in ('左口左竖', '左口横折', '左口底横', '下口左竖', '下口横折', '下口底横'):
            pressure = brush_pressure_profile(name, pts, base)
            self.assertAlmostEqual(pressure[50], .22 * .30 if name.startswith('下口') else .28)
            self.assertLessEqual(pressure.max(), .30 + 1e-9)
            self.assertLessEqual(brush_pressure_profile(name, pts, np.ones(101)).max(), .60)
        # Use a full-sized fold so the return exits the four-pixel shallow plateau.
        bent = 10. * np.array([[0., 0.], [1., 0.], [2., 0.], [2., 1.], [2., 2.]])
        folded = brush_pressure_profile('下口横折', bent, np.full(5, .5))
        self.assertLess(folded[2], folded[-1])
        for name in ('右合人字捺', '大字长捺'):
            pressure = brush_pressure_profile(name, pts, base)
            self.assertAlmostEqual(pressure[-1], .04)
            self.assertTrue(np.all(np.diff(pressure[85:]) <= 1e-10))
        horizontal = brush_pressure_profile('大字长横', pts, base)
        self.assertTrue(np.isfinite(horizontal).all())
        self.assertTrue(np.all(horizontal >= .04))

    def test_crisp_entries_folds_and_exposed_tips(self):
        g = build_geometry(brush_depth=5.)
        for char in ('哈', '工'):
            medians, pressures, metas = get_logo_character_strokes(char)
            for points, pressure, meta in zip(medians, pressures, metas):
                if meta['name'] in ('左口横折', '右合中横', '下口横折', '工字上横'):
                    self.assertLess(points[1, 0], points[0, 0])
                    self.assertLess(pressure[0], .1)
                if meta['name'] in ('右合中横', '右合人字撇', '工字下横'):
                    self.assertAlmostEqual(pressure[-1], .04)
        for stroke in g['strokes']:
            if stroke['stroke_name'] in ('左口横折', '下口横折'):
                self.assertGreaterEqual(len(stroke['draw_segment_ids']), 3)

    def test_ha_mouth_strokes_overlap_at_corners(self):
        medians, pressures, _ = get_logo_character_strokes('哈')
        for fold, bottom in ((1, 2), (7, 8)):
            # Font Y points up: vertical stroke extends below the bottom stroke.
            self.assertLess(medians[fold][-1, 1], medians[bottom][:, 1].min())
            self.assertLess(medians[bottom][0, 0], medians[fold][-1, 0])
            self.assertGreater(medians[bottom][-1, 0], medians[fold][-1, 0])
            self.assertGreaterEqual(pressures[fold][-1], .24 * .30 if fold == 7 else .30)
            self.assertGreaterEqual(pressures[bottom][0], .24 * .30 if bottom == 8 else .30)
            self.assertGreaterEqual(pressures[bottom][-1], .24 * .30 if bottom == 8 else .30)

    def test_mouth_horizontal_extends_before_folding_back(self):
        medians, _, _ = get_logo_character_strokes('哈')
        for index in (1, 7):
            points = medians[index]
            peak = int(np.argmax(points[:, 0]))
            # Library uses 1000/max(image dimensions) scale.
            self.assertGreater(peak, 0)
            self.assertLess(peak, len(points)-2)
            self.assertLess(points[peak+1, 0], points[peak, 0])
            self.assertLess(points[peak+1, 1], points[peak, 1])
            self.assertGreater(points[peak, 0] - points[-1, 0], 50.)

    def test_fold_lifts_at_outer_tip_then_presses_on_return(self):
        medians, pressures, _ = get_logo_character_strokes('哈')
        for index in (1, 7):
            points, pressure = medians[index], pressures[index]
            peak = int(np.argmax(points[:, 0]))
            self.assertLessEqual(pressure[peak], .101)
            # Compare the shallow plateau over the last half of the outgoing edge.
            outgoing = np.arange(max(0, peak-2), peak+1)
            np.testing.assert_allclose(pressure[outgoing], pressure[peak], atol=.002)
            self.assertGreater(np.max(pressure[:max(1, peak-5)]), pressure[peak] + .08)
            self.assertGreater(np.max(pressure[peak+1:peak+9]),
                               pressure[peak] + .08 * (.30 if index == 7 else 1.))
            self.assertGreater(pressure.min(), 0.)
            g = build_geometry(text='哈', brush_depth=5.)
            stroke = g['strokes'][index]
            phases = [seg['phase'] for seg in g['segments'] if seg['stroke_id'] == stroke['stroke_id']]
            self.assertEqual(phases.count('DESCEND'), 1)
            self.assertEqual(phases.count('LIFT'), 1)

    def test_gong_first_fold_lifts_outward_and_presses_on_return(self):
        medians, pressures, _ = get_logo_character_strokes('工')
        np.testing.assert_allclose(medians[0][-1], medians[1][0])
        self.assertAlmostEqual(pressures[0][-1], .125)
        self.assertAlmostEqual(pressures[1][0], .125)
        np.testing.assert_allclose(pressures[0][-3:], .125, atol=.002)
        self.assertGreater(np.max(pressures[0][:-5]), .225)
        self.assertGreater(np.max(pressures[1][1:9]), .225)
        self.assertLess(medians[1][1, 0], medians[1][0, 0])
        self.assertLess(medians[1][1, 1], medians[1][0, 1])
        g = build_geometry(text='工', brush_depth=5.)
        phases = [seg['phase'] for seg in g['segments']]
        self.assertEqual(phases.count('DESCEND'), 1)
        self.assertEqual(phases.count('LIFT'), 1)
        top, vertical = g['strokes'][:2]
        np.testing.assert_allclose(top['source_polyline_mm'][-1], vertical['source_polyline_mm'][0])
        self.assertAlmostEqual(top['source_polyline_mm'][-1][2], 419.5)

    def test_gong_second_fold_is_lighter_only_near_join(self):
        points = np.column_stack([np.linspace(0., 100., 101), np.zeros(101)])
        for name, turn_index, away_index in (('工字中竖', -1, -22), ('工字下横', 0, 21)):
            pressure = brush_pressure_profile(name, points, np.full(101, .5))
            self.assertAlmostEqual(pressure[turn_index], .5 * .70)
            self.assertAlmostEqual(pressure[away_index], .5)
            window = pressure[-21:] if turn_index == -1 else pressure[:21][::-1]
            self.assertTrue(np.all(np.diff(window) <= 1e-10))
        g = build_geometry(text='工', brush_depth=5.)
        middle, bottom = g['strokes'][1:]
        np.testing.assert_allclose(middle['source_polyline_mm'][-1][:2], bottom['source_polyline_mm'][0][:2])
        for before, after in zip(g['segments'], g['segments'][1:]):
            np.testing.assert_allclose(before['end_tip_mm'], after['start_tip_mm'], atol=1e-9)
        phases = [seg['phase'] for seg in g['segments']]
        self.assertEqual(phases.count('DESCEND'), 1)
        self.assertEqual(phases.count('LIFT'), 1)

    def test_gong_depth_is_independent_of_character_scale(self):
        g = build_geometry(brush_depth=5.)
        _, thickness, _ = get_logo_character_strokes('工')
        strokes = [stroke for stroke in g['strokes'] if stroke['character'] == '工']
        for stroke, pressure in zip(strokes, thickness):
            points = np.asarray(stroke['source_polyline_mm'])
            # Simplification preserves endpoints, whose depth must not shrink to 70%.
            np.testing.assert_allclose(points[[0, -1], 2],
                                       420. - 5. * .8 * pressure[[0, -1]], atol=1e-9)
        self.assertEqual(g['cells'][1]['character_scale'], .70)

    def test_da_horizontal_has_a_returning_hook(self):
        medians, thickness, _ = get_logo_character_strokes('大')
        points = medians[0]
        turn = int(np.argmax(points[:, 0]))
        self.assertLess(turn, len(points) - 2)
        self.assertGreater(points[turn, 0] - points[-1, 0], 20.)
        self.assertGreater(points[-1, 1] - points[turn, 1], 20.)
        self.assertLess(points[1, 0], points[0, 0])
        self.assertAlmostEqual(thickness[0][-1], .04)
        g = build_geometry(text='大', brush_depth=5.)
        stroke = g['strokes'][0]
        first = g['segments'][stroke['draw_segment_ids'][0]]
        last = g['segments'][stroke['draw_segment_ids'][-1]]
        self.assertEqual(first['phase'], 'DRAW')
        self.assertEqual(last['phase'], 'DRAW')
        self.assertGreaterEqual(len(stroke['draw_segment_ids']), 3)
        self.assertAlmostEqual(last['end_tip_mm'][2], 419.8)
        phases = [s['phase'] for s in g['segments'] if s['stroke_id'] == 0]
        self.assertEqual(phases.count('DESCEND'), 1)
        self.assertEqual(phases.count('LIFT'), 1)

    def test_brush_depth_variations(self):
        """测试毛笔下压进给参数 brush_depth 的物理下压效果。"""
        # brush_depth=0 时退化为完全平面书写 (Z=420.0)
        g_flat = build_geometry(brush_depth=0.0)
        for s in g_flat['segments']:
            if s['phase'] == 'DRAW':
                curve = ArcCurve(s['curve'])
                pts = curve.at(np.linspace(0, curve.length, 51))
                np.testing.assert_allclose(pts[:, 2], 420.0, atol=1e-9)

        # brush_depth=1.5 时，书写段 Z 在 [418.5, 420.0] 范围内随笔宽连续变化
        g_deep = build_geometry(brush_depth=1.5)
        draw_z = []
        for s in g_deep['segments']:
            if s['phase'] == 'DRAW':
                curve = ArcCurve(s['curve'])
                pts = curve.at(np.linspace(0, curve.length, 51))
                draw_z.extend(pts[:, 2])
        self.assertLess(min(draw_z), 419.0)
        self.assertGreater(max(draw_z), 419.5)


class LogoKinematicsAndTimingTests(unittest.TestCase):
    """测试运动学逆解锁定、时间网格、限位约束与导出文件验证。"""

    @classmethod
    def setUpClass(cls):
        cls.geometry = build_geometry(brush_depth=1.0)
        cls.limits = MotionLimits(write_speed=40., travel_speed=60., vertical_speed=20.)
        cls.trajectory, cls.report = plan_trajectory(cls.geometry, cls.limits)

    def test_timing_minimum_and_subsecond_segments(self):
        """测试单段最小持续时长保护逻辑。"""
        durations = [record['duration_s'] for record in self.report['segments']]
        self.assertGreaterEqual(min(durations), 0.5)
        self.assertLess(min(durations), 1.0)
        zeros = np.zeros((3, 3))
        joint_zeros = np.zeros((3, 6))
        self.assertEqual(required_stretch((zeros, zeros, zeros),
                                         (joint_zeros, joint_zeros, joint_zeros),
                                         self.limits, 'DRAW'), 0.)

    def test_forward_kinematics_and_timeline(self):
        """测试 1 ms 时间网格以及 POE 正运动学闭环精度 (误差 < 1e-5 mm)。"""
        t = self.trajectory['time']
        q = self.trajectory['q']
        tip = self.trajectory['tip']
        self.assertAlmostEqual(np.diff(t)[0], DT)
        recovered, _, rotations = forward_tip(q, self.geometry['tip_offset_tool_z_mm'])
        max_error = np.linalg.norm(recovered - tip, axis=1).max()
        self.assertLess(max_error, 1e-5)
        self.assertLess(np.max(np.abs(rotations - R_HOLD)), 1e-8)

    def test_joint_limits_and_dynamics(self):
        """测试关节位置限位及速度、加速度、加加速度动力学上限。"""
        q = self.trajectory['q']
        qd = numerical_derivatives(q, DT)
        qdeg = np.rad2deg(q)
        for i in range(6):
            self.assertTrue(np.all(qdeg[:, i] >= self.limits.joint_limits_deg[i, 0]))
            self.assertTrue(np.all(qdeg[:, i] <= self.limits.joint_limits_deg[i, 1]))
        for deriv, bound in zip(qd, (self.limits.joint_speed_deg, self.limits.joint_accel_deg, self.limits.joint_jerk_deg)):
            peak = np.max(np.abs(np.rad2deg(deriv)), axis=0)
            self.assertTrue(np.all(peak <= bound * 1.001))

    def test_export_file_verification(self):
        """测试轨迹导出文件的格式与完整性。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            export_trajectory(out, self.geometry, self.trajectory, self.report)
            deg_file = out / 'writing_joint_deg.txt'
            rad_file = out / 'writing_joint_timed_rad.txt'
            self.assertTrue(deg_file.exists())
            self.assertTrue(rad_file.exists())
            self.assertEqual(len(deg_file.read_text().strip().splitlines()), len(self.trajectory['time']))


class LocalDrawingTimingTests(unittest.TestCase):
    """测试第四次迭代引入的局部自适应时间律 (LocalTimeLaw)。"""

    @classmethod
    def setUpClass(cls):
        cls.geometry = build_geometry(z=593., x_range=(480., 620.),
                                      y_range=(-130., 130.), lift=10.,
                                      tip_offset=0., brush_depth=5.)
        cls.limits = MotionLimits(write_speed=50., travel_speed=80., vertical_speed=40.,
                                  cart_accel=150., cart_jerk=3000.,
                                  joint_speed_deg=np.full(6, 50.))
        cls.old, cls.old_report = plan_trajectory(cls.geometry, cls.limits, adaptive_drawing=False)
        cls.new, cls.new_report = plan_trajectory(cls.geometry, cls.limits)

    def test_long_stroke_and_startup_improve(self):
        """测试局部自适应时间律缩短总时长，并显著加速长笔画与起步阶段。"""
        # 笔画已全部光滑，统一时间律下也不慢，总时长只要求缩短；
        # 3 = “哈”字撇，长且光滑、主要受速度限制，局部时间律收益最明显。
        self.assertLess(self.new_report['duration_s'], self.old_report['duration_s'])
        records = [next(r for r in report['segments'] if r['stroke_id'] == 3 and r['phase'] == 'DRAW')
                   for report in (self.old_report, self.new_report)]
        self.assertLess(records[1]['duration_s'], records[0]['duration_s'] * .7)
        startup = []
        for trajectory, record in zip((self.old, self.new), records):
            a, b = record['start_index'], record['end_index']
            distance = np.linalg.norm(trajectory['tip'][a:b+1] - trajectory['tip'][a], axis=1)
            startup.append(np.flatnonzero(distance >= 1.)[0] * DT)
        self.assertLess(startup[1], startup[0] * .5)

    def test_original_stops_and_air_motion_are_preserved(self):
        """测试局部时间律保持了原有的顿笔停稳零冲击性质，且空中平移段耗时保持不变。"""
        for old, new in zip(self.old_report['segments'], self.new_report['segments']):
            self.assertEqual((old['phase'], old['stroke_id']), (new['phase'], new['stroke_id']))
            a, b = new['start_index'], new['end_index']
            for field in ('velocity', 'acceleration', 'jerk'):
                np.testing.assert_allclose(self.new[field][[a, b]], 0., atol=1e-7)
            np.testing.assert_allclose(self.old['tip'][[old['start_index'], old['end_index']]],
                                       self.new['tip'][[a, b]], atol=1e-8)
            if new['phase'] != 'DRAW':
                self.assertEqual(old['duration_s'], new['duration_s'])

    def test_local_law_is_monotone_and_derivatives_agree(self):
        """测试 LocalTimeLaw 的严格单调性以及各阶链式求导公式与有限差分一致性。"""
        stroke = self.geometry['strokes'][12]
        arc = ArcCurve(self.geometry['segments'][stroke['draw_segment_ids'][0]]['curve'])
        law = LocalTimeLaw(arc, self.limits)
        tau = np.linspace(0., 1., 10001)
        fields = law.at(tau)
        self.assertEqual(fields[0][0], 0.)
        self.assertAlmostEqual(fields[0][-1], 1.)
        self.assertTrue(np.all(np.diff(fields[0]) >= 0.))
        for field in fields[1:]:
            np.testing.assert_allclose(field[[0, -1]], 0., atol=1e-8)
        step = 1e-6
        minus, plus = law.at(tau[3:-3] - step), law.at(tau[3:-3] + step)
        for order in range(3):
            numerical = (plus[order] - minus[order]) / (2 * step)
            np.testing.assert_allclose(numerical, fields[order+1][3:-3], rtol=.003, atol=.01)

    def test_local_timing_respects_cartesian_and_joint_limits(self):
        """测试局部时间重分配下，所有末端与关节动力学指标严格满足限制。"""
        for key, limit in (('velocity', self.limits.write_speed),

                           ('acceleration', self.limits.cart_accel),
                           ('jerk', self.limits.cart_jerk)):
            for record in self.new_report['segments']:
                a, b = record['start_index'], record['end_index']
                bound = self.limits.phase_speed(record['phase'], record['length_mm']) if key == 'velocity' else limit
                self.assertLessEqual(np.linalg.norm(self.new[key][a:b+1], axis=1).max(), bound * 1.001)
        for derivative, bound in zip(numerical_derivatives(self.new['q'], DT),
                                     (self.limits.joint_speed_deg, self.limits.joint_accel_deg,
                                      self.limits.joint_jerk_deg)):
            self.assertTrue(np.all(np.max(np.abs(np.rad2deg(derivative)), axis=0) <= bound * 1.001))
        # Include TXT rounding and independent FK in the production-size case.
        with tempfile.TemporaryDirectory() as directory:
            export_trajectory(Path(directory), self.geometry, self.new, self.new_report)

class SmoothTimingTests(unittest.TestCase):
    """在实机默认字框与笔深下比较固定 jerk 配置，允许独立调整 CLI 默认值。"""

    @classmethod
    def setUpClass(cls):
        args = create_parser().parse_args([])
        cls.geometry = build_geometry(z=args.z, x_range=args.x, y_range=args.y, lift=args.lift,
                                      tip_offset=args.tip_offset, brush_depth=args.brush_depth,
                                      margin=args.margin, gap=args.gap,
                                      tolerance=args.curve_tolerance, corner_angle=args.corner_angle)
        cls.geometry_before = json.loads(json.dumps(cls.geometry))
        cls.limits = MotionLimits(write_speed=args.write_speed, long_write_speed=args.long_write_speed,
                                  travel_speed=args.travel_speed, vertical_speed=args.vertical_speed,
                                  cart_accel=args.cart_accel, cart_jerk=1500.,
                                  joint_speed_deg=np.array(args.joint_vmax_deg),
                                  joint_accel_deg=np.array(args.joint_amax_deg),
                                  joint_jerk_deg=np.array(args.joint_jmax_deg))
        cls.new, cls.report = plan_trajectory(cls.geometry, cls.limits)
        previous_limits = MotionLimits(write_speed=args.write_speed, long_write_speed=args.long_write_speed,
                                      travel_speed=args.travel_speed, vertical_speed=args.vertical_speed,
                                      cart_accel=args.cart_accel, cart_jerk=3000.,
                                      joint_speed_deg=np.array(args.joint_vmax_deg),
                                      joint_accel_deg=np.array(args.joint_amax_deg),
                                      joint_jerk_deg=np.full(6, 1000.))
        cls.old, cls.old_report = plan_trajectory(cls.geometry, previous_limits)

    def test_acceleration_changes_are_reduced_and_export_passes(self):
        self.assertLessEqual(self.report['max_tip_jerk_mm_s3'], 1500.)
        self.assertLessEqual(max(self.report['max_joint_jerk_deg_s3']), 300.)
        # Compare actual 1 ms acceleration changes, not just configured limits.
        for field in ('acceleration', 'q_acceleration'):
            old_step = np.linalg.norm(np.diff(self.old[field], axis=0), axis=1).max()
            new_step = np.linalg.norm(np.diff(self.new[field], axis=0), axis=1).max()
            self.assertLess(new_step, .80 * old_step)
        self.assertLess(self.report['duration_s'], self.old_report['duration_s'] * 1.25)
        with tempfile.TemporaryDirectory() as directory:
            export_trajectory(Path(directory), self.geometry, self.new, self.report)

    def test_path_pressure_and_stopped_corners_are_preserved(self):
        self.assertEqual(self.geometry, self.geometry_before)
        self.assertEqual(len(self.old['records']), len(self.new['records']))
        for old, new in zip(self.old['records'], self.new['records']):
            self.assertEqual((old['phase'], old['stroke_id'], old['length_mm']),
                             (new['phase'], new['stroke_id'], new['length_mm']))
            old_points = self.old['tip'][old['start_index']:old['end_index']+1]
            new_points = self.new['tip'][new['start_index']:new['end_index']+1]
            np.testing.assert_allclose(old_points[[0, -1]], new_points[[0, -1]], atol=1e-8)
            # Including Z: retiming cannot change the amount of brush depression.
            np.testing.assert_allclose(old_points.min(axis=0), new_points.min(axis=0), atol=.003)
            np.testing.assert_allclose(old_points.max(axis=0), new_points.max(axis=0), atol=.003)
            for field in ('velocity', 'acceleration', 'jerk'):
                np.testing.assert_allclose(self.new[field][[new['start_index'], new['end_index']]],
                                           0., atol=1e-7)


if __name__ == '__main__':
    unittest.main()
