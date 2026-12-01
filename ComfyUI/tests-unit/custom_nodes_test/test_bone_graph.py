import importlib.util
import json
import math
from copy import deepcopy
from pathlib import Path
import sys
import types
import unittest

import torch

from test_bone_prompt import attention


ROOT = Path(__file__).resolve().parents[2] / "custom_nodes/bone_prompt"
package = types.ModuleType("bone_graph_test")
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
for name in ("core", "graph"):
    spec = importlib.util.spec_from_file_location(f"{package.__name__}.{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    setattr(package, name, module)
graph = package.graph
core = package.core


class BoneGraphTests(unittest.TestCase):
    def test_local_route_offset_follows_bone_direction(self):
        for points, offset in ((((0.2, 0.3), (0.5, 0.3)), (0.025, 0.05)),
                               (((0.3, 0.2), (0.3, 0.5)), (-0.05, 0.025))):
            binding = {**self.bindings()[0], "points": points, "radius": 0.05,
                       "overlap_mode": "nearest", "route_samples": 4}
            local = graph.build_routes([{**binding, "route_offset_local": (0.5, 1)}], 32, 32)
            absolute = graph.build_routes([{**binding, "route_offset": offset}], 32, 32)
            self.assertEqual(local, absolute)
        with self.assertRaisesRegex(ValueError, "nonzero bone length"):
            graph.build_routes([{**binding, "points": ((0.3, 0.3), (0.3, 0.3)),
                                 "route_offset_local": (1, 0)}], 32, 32)
        for source in ({"route_offset_local": [0, 3]},
                       {"route_offset_local": [0, 0], "route_offset": [0, 0]}):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "route_offset_local"):
                graph.prepare_graph_bindings(self.bindings(), [source, {}, {}])

    def test_route_offset_shifts_coverage_without_mutating_pose(self):
        for samples in (1, 4):
            binding = self.bindings()[0]
            binding.update(route_samples=samples, overlap_mode="nearest")
            points = binding["points"]
            original = graph.build_routes([binding], 32, 32)["spatial"][0]
            shifted = graph.build_routes([{**binding, "route_offset": (0, 1 / 32)}], 32, 32)["spatial"][0]
            self.assertEqual(shifted[0], tuple(index + 32 for index in original[0]))
            torch.testing.assert_close(torch.tensor(shifted[1]), torch.tensor(original[1]))
            self.assertEqual(binding["points"], points)
        for value in ([0], [0, 0, 0], [True, 0], [0, float("nan")], [0.2, 0]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "route_offset"):
                graph.prepare_graph_bindings(self.bindings(), [{"route_offset": value}, {}, {}])

    def test_route_min_weight_preserves_ownership_and_default(self):
        for samples in (1, 4):
            bindings = self.bindings()
            for binding in bindings:
                binding.update(overlap_mode="nearest", route_samples=samples)
            original = graph.build_routes(bindings, 16, 16)
            bindings[0]["route_min_weight"] = 0.9
            adjusted = graph.build_routes(bindings, 16, 16)
            self.assertEqual(original["owned"], adjusted["owned"])
            self.assertEqual(original["background"], adjusted["background"])
            self.assertEqual(original["spatial"][0][0], adjusted["spatial"][0][0])
            self.assertEqual(adjusted["spatial"][1:], original["spatial"][1:])
            for before, after in zip(original["spatial"][0][1], adjusted["spatial"][0][1]):
                self.assertEqual(after, max(before, 0.9) if before > 0 else 0)

        for value in (-0.1, 1.1, float("nan"), "0.5"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "route_min_weight"):
                graph.prepare_graph_bindings(self.bindings(), [{"route_min_weight": value}, {}, {}])

    def test_bias_phrase_resolves_only_unambiguous_aligned_tokens(self):
        class Clip:
            def __init__(self, full, part):
                self.full, self.part = full, part

            def tokenize(self, text):
                return self.full if text == "full" else self.part

        def tokens(l, g=None):
            return {name: [[(token, 1.0) for token in ids]]
                    for name, ids in (("l", l), ("g", l if g is None else g))}

        part = tokens([49406, 12, 13, 49407, 0])
        full = tokens([49406, 10, 12, 13, 15, 49407, 0])
        self.assertEqual(graph.resolve_bias_phrase(Clip(full, part), "full", "part"), [2, 3])
        repeated = tokens([49406, 12, 13, 12, 13, 49407])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            graph.resolve_bias_phrase(Clip(repeated, part), "full", "part")
        mismatch = tokens([49406, 10, 12, 13, 49407], [49406, 12, 13, 10, 49407])
        with self.assertRaisesRegex(ValueError, "align"):
            graph.resolve_bias_phrase(Clip(mismatch, part), "full", "part")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            graph.resolve_bias_phrase(Clip(tokens([49406, 10, 49407]), part), "full", "part")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            graph.resolve_bias_phrase(Clip(full, part), "full", "")
        embedded = tokens([49406, torch.ones(2, 2), 49407])
        with self.assertRaisesRegex(ValueError, "custom embedding"):
            graph.resolve_bias_phrase(Clip(embedded, part), "full", "part")

    def bindings(self):
        return [
            {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
             "points": ((0.08, 0.25), (0.25, 0.25)), "radius": 0.035,
             "start": 0, "end": 1, "strength": 0.8, "self_attention_strength": 1, "routing_mode": "graph"},
            {"person": 0, "bone": "right_forearm", "joints": (3, 4),
             "points": ((0.25, 0.25), (0.45, 0.25)), "radius": 0.035,
             "start": 1, "end": 2, "strength": 0.8, "self_attention_strength": 1, "routing_mode": "graph"},
            {"person": 1, "bone": "left_forearm", "joints": (6, 7),
             "points": ((0.65, 0.25), (0.9, 0.25)), "radius": 0.035,
             "start": 2, "end": 3, "strength": 0.8, "self_attention_strength": 1, "routing_mode": "graph"},
        ]

    def case(self):
        bindings = self.bindings()
        q = torch.zeros(2, 8 * 16, 4, dtype=torch.float64)
        k = torch.zeros(2, 2 + len(bindings), 4, dtype=torch.float64)
        v = k.clone()
        v[:, :2] = 2
        for index, value in enumerate((6, 10, 20)):
            v[:, index + 2] = value
        options = {"n_heads": 2, "activations_shape": [2, 4, 8, 16], "block": ("output", 0),
                   "bone_prompt": {"base_tokens": 2, "bone_tokens": 3, "bindings": bindings,
                                   "routing_mode": "graph", "route_cache": {}}}
        return q, k, v, options

    def test_partition_covers_every_cell_once_and_is_order_independent(self):
        bindings = self.bindings()
        plan = graph.build_routes(bindings, 8, 16)
        indices = list(plan["background"]) + [index for group in plan["owned"] for index in group]
        self.assertEqual(sorted(indices), list(range(128)))
        self.assertEqual(len(indices), len(set(indices)))
        reversed_plan = graph.build_routes(bindings[::-1], 8, 16)
        for i, binding in enumerate(bindings):
            self.assertEqual(plan["owned"][i], reversed_plan["owned"][2 - i])

    def test_joint_neighbors_share_keys_without_cross_person_keys(self):
        plan = graph.build_routes(self.bindings(), 8, 16)
        self.assertTrue(set(plan["owned"][1]).issubset(plan["allowed"][0]))
        self.assertFalse(set(plan["owned"][2]).intersection(plan["allowed"][0]))
        self.assertFalse(set(plan["owned"][0]).intersection(plan["allowed"][2]))

    def test_cross_schedule_gate_is_per_binding_and_batch(self):
        q, k, v, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        bindings[0]["cross_gate"] = torch.tensor([0.0, 1.0], dtype=q.dtype).reshape(2, 1, 1)
        bindings[1]["cross_gate"] = 0.0
        bindings[2]["cross_gate"] = 0.0
        output = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(output[0], torch.full_like(output[0], 2))
        self.assertGreater(output[1].max().item(), 2)
        bindings[0]["cross_gate"] = 0.0
        torch.testing.assert_close(graph.graph_cross_attention(q, k, v, options, attention), torch.full_like(q, 2))

    def test_cross_schedule_window_validation(self):
        prepared = graph.prepare_graph_bindings(self.bindings(), [{"cross_start_percent": 0.2}, {}, {}])
        self.assertEqual((prepared[0]["cross_start_percent"], prepared[0]["cross_end_percent"]), (0.2, 1.0))
        for config in ({"cross_start_percent": -0.1}, {"cross_end_percent": 1.1},
                       {"cross_start_percent": 0.5, "cross_end_percent": 0.5},
                       {"cross_start_percent": float("nan")}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "cross_start_percent"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])
        for config in ({"cross_fade": 0.2}, {"cross_start_percent": 0.2, "cross_fade": 0.6},
                       {"cross_end_percent": 0.8, "cross_fade": float("nan")}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "cross_fade"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])

    def test_joint_falloff_reduces_endpoint_weights_without_changing_ownership(self):
        binding = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                   "points": ((0.2, 0.5), (0.8, 0.5)), "radius": 0.04,
                   "overlap_mode": "nearest"}
        plain = graph.build_routes([binding], 32, 32)
        tapered = graph.build_routes([{**binding, "joint_falloff": 0.25}], 32, 32)
        self.assertEqual(plain["owned"], tapered["owned"])
        indices, weights = plain["spatial"][0]
        tapered_indices, tapered_weights = tapered["spatial"][0]
        self.assertEqual(indices, tapered_indices)
        for index, original, actual in zip(indices, weights, tapered_weights):
            x = (index % 32 + 0.5) / 32
            position = (x - 0.2) / 0.6
            expected_factor = max(0.0, min(1.0, position / 0.25, (1 - position) / 0.25))
            self.assertAlmostEqual(actual, original * expected_factor)
        self.assertTrue(any(actual < original for original, actual in zip(weights, tapered_weights)))
        self.assertTrue(any(actual == original for original, actual in zip(weights, tapered_weights)))

    def test_joint_falloff_defaults_to_zero_and_rejects_invalid_values(self):
        prepared = graph.prepare_graph_bindings(self.bindings(), [{}, {}, {}])
        self.assertTrue(all(binding["joint_falloff"] == 0 for binding in prepared))
        for value in (-0.1, 0.51, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "joint_falloff"):
                graph.prepare_graph_bindings(self.bindings(), [{"joint_falloff": value}, {}, {}])

    def test_focus_concentrates_cross_attention_along_the_bone(self):
        binding = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                   "points": ((0.2, 0.5), (0.8, 0.5)), "radius": 0.04,
                   "overlap_mode": "nearest"}
        for samples in (1, 4):
            with self.subTest(samples=samples):
                plain = graph.build_routes([{**binding, "route_samples": samples}], 32, 32)
                focused = graph.build_routes([{**binding, "route_samples": samples,
                                               "focus_position": 0.5, "focus_sigma": 0.2}], 32, 32)
                indices, weights = focused["spatial"][0]
                original = dict(zip(*plain["spatial"][0]))
                self.assertEqual(set(indices), set(original))
                ratios = {i: w / original[i] for i, w in zip(indices, weights)}
                middle = max(indices, key=lambda i: ratios[i])
                edge = min(indices, key=lambda i: ratios[i])
                self.assertLess(abs((middle % 32 + 0.5) / 32 - 0.5), 0.05)
                self.assertGreater(ratios[middle], 0.95)
                self.assertLess(ratios[edge], 0.2)
                self.assertTrue(all(0 < ratio <= 1 for ratio in ratios.values()))

    def test_focus_configuration_validation(self):
        prepared = graph.prepare_graph_bindings(self.bindings(), [{"focus_sigma": 0.2}, {}, {}])
        self.assertEqual((prepared[0]["focus_position"], prepared[0]["focus_sigma"]), (0.5, 0.2))
        for config in ({"focus_sigma": 0}, {"focus_sigma": float("nan")},
                       {"focus_sigma": 0.2, "focus_position": 1.1}, {"focus_position": 0.5},
                       {"focus_gain": 2}, {"focus_sigma": 0.2, "focus_gain": float("inf")},
                       {"focus_sigma": 0.2, "focus_gain": 0}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "focus_"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])
        tiny = graph.prepare_graph_bindings(self.bindings(), [{"focus_sigma": 1e-320}, {}, {}])
        graph.build_routes(tiny, 8, 16)

    def test_focus_gain_restores_weight_without_exceeding_unfocused_route(self):
        binding = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                   "points": ((0.2, 0.5), (0.8, 0.5)), "radius": 0.04,
                   "overlap_mode": "nearest"}
        for samples in (1, 4):
            with self.subTest(samples=samples):
                binding["route_samples"] = samples
                plain = graph.build_routes([binding], 32, 32)["spatial"][0]
                focus = {**binding, "focus_position": 0.5, "focus_sigma": 0.2}
                normal = graph.build_routes([focus], 32, 32)["spatial"][0]
                boosted = graph.build_routes([{**focus, "focus_gain": 2}], 32, 32)["spatial"][0]
                plain, normal, boosted = (dict(zip(*item)) for item in (plain, normal, boosted))
                self.assertEqual(plain.keys(), boosted.keys())
                self.assertTrue(all(normal[i] <= boosted[i] <= plain[i] for i in boosted))
                self.assertTrue(any(normal[i] < boosted[i] for i in boosted))

    def test_focus_does_not_transfer_supersampled_ownership_to_other_bones(self):
        first = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                 "points": ((0.2, 0.48), (0.8, 0.48)), "radius": 0.07,
                 "overlap_mode": "nearest", "route_samples": 4}
        second = {**first, "person": 1, "bone": "left_forearm",
                  "points": ((0.2, 0.52), (0.8, 0.52))}
        original = graph.build_routes([first, second], 32, 32)
        focused = graph.build_routes([{**first, "focus_position": 0.5, "focus_sigma": 0.05}, second], 32, 32)
        self.assertEqual(original["owned"], focused["owned"])
        self.assertEqual(original["background"], focused["background"])
        self.assertNotEqual(original["spatial"][0][1], focused["spatial"][0][1])

    def test_focus_side_prefers_requested_side_and_keeps_ownership(self):
        binding = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                   "points": ((0.2, 0.5), (0.8, 0.5)), "radius": 0.1,
                   "overlap_mode": "nearest", "focus_position": 0.5, "focus_sigma": 0.2}
        for samples in (1, 4):
            with self.subTest(samples=samples):
                binding["route_samples"] = samples
                plain = graph.build_routes([binding], 32, 32)
                side = graph.build_routes([{**binding, "focus_side": 0.5, "focus_side_sigma": 0.3}], 32, 32)
                self.assertEqual(plain["owned"], side["owned"])
                weights = dict(zip(*side["spatial"][0]))
                self.assertGreater(weights[18 * 32 + 16], weights[13 * 32 + 16])

    def test_focus_side_configuration_validation(self):
        config = {"focus_sigma": 0.2, "focus_side": 0.5}
        prepared = graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])
        self.assertEqual((prepared[0]["focus_side"], prepared[0]["focus_side_sigma"]), (0.5, 0.5))
        for invalid in ({"focus_side": 0.5}, {"focus_sigma": 0.2, "focus_side_sigma": 0.2},
                        {"focus_sigma": 0.2, "focus_side": 2},
                        {"focus_sigma": 0.2, "focus_side": 0, "focus_side_sigma": 0}):
            with self.subTest(config=invalid), self.assertRaisesRegex(ValueError, "focus_"):
                graph.prepare_graph_bindings(self.bindings(), [invalid, {}, {}])

    def test_single_sample_side_uses_configured_radius_not_grid_margin(self):
        binding = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                   "points": ((0.2, 0.5), (0.8, 0.5)), "radius": 0.1,
                   "overlap_mode": "nearest", "focus_position": 0.5, "focus_sigma": 0.2}
        plain = dict(zip(*graph.build_routes([binding], 32, 32)["spatial"][0]))
        side = dict(zip(*graph.build_routes([{**binding, "focus_side": 0.5, "focus_side_sigma": 0.3}], 32, 32)["spatial"][0]))
        index = 18 * 32 + 16
        signed = ((18 + 0.5) / 32 - 0.5) / binding["radius"]
        expected = math.exp(-0.5 * ((signed - 0.5) / 0.3) ** 2)
        self.assertAlmostEqual(side[index] / plain[index], expected)

    def test_supersampled_routes_measure_coverage_and_keep_unique_owners(self):
        bindings = self.bindings()
        for binding in bindings:
            binding.update(overlap_mode="nearest", route_samples=4)
        plan = graph.build_routes(bindings, 8, 16)
        reverse = graph.build_routes(bindings[::-1], 8, 16)
        all_owned = [index for group in plan["owned"] for index in group]
        self.assertEqual(len(all_owned), len(set(all_owned)))
        self.assertEqual(len(all_owned) + len(plan["background"]), 128)
        for i, (indices, weights) in enumerate(plan["spatial"]):
            self.assertEqual(set(indices), set(plan["owned"][i]))
            self.assertEqual(plan["owned"][i], reverse["owned"][2 - i])
            self.assertTrue(all(0 < weight <= 1 for weight in weights))
        self.assertTrue(any(0 < weight < 0.5 for _, weights in plan["spatial"] for weight in weights))

    def test_supersampled_routing_responds_to_subcell_position(self):
        binding = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                   "points": ((0.2, 0.25), (0.8, 0.25)), "radius": 0.04,
                   "overlap_mode": "nearest", "route_samples": 8}
        shifted = {**binding, "points": ((0.2, 0.30), (0.8, 0.30))}
        original = graph.build_routes([binding], 8, 16)
        moved = graph.build_routes([shifted], 8, 16)
        self.assertNotEqual(original["spatial"], moved["spatial"])
        self.assertTrue(original["spatial"][0][0])
        self.assertTrue(moved["spatial"][0][0])

    def test_supersampled_cross_attention_scales_change_by_coverage(self):
        binding = {"person": 0, "bone": "right_upper_arm", "joints": (2, 3),
                   "points": ((0.2, 0.25), (0.8, 0.25)), "radius": 0.04,
                   "overlap_mode": "nearest", "route_samples": 4,
                   "start": 0, "end": 1, "strength": 0.5}
        q = torch.zeros(1, 8 * 16, 4, dtype=torch.float32)
        k = torch.zeros(1, 2, 4, dtype=q.dtype)
        v = torch.tensor([[[2.0] * 4, [10.0] * 4]], dtype=q.dtype)
        options = {"n_heads": 2, "activations_shape": [1, 4, 8, 16], "block": ("output", 0),
                   "bone_prompt": {"base_tokens": 1, "bone_tokens": 1, "bindings": [binding],
                                   "route_cache": {}}}
        actual = graph.graph_cross_attention(q, k, v, options, attention)
        expected = torch.full_like(actual, 2.0)
        indices, weights = graph.build_routes([binding], 8, 16)["spatial"][0]
        for index, weight in zip(indices, weights):
            expected[:, index] += weight * 0.5 * 8.0
        torch.testing.assert_close(actual, expected)

    def test_route_samples_preserves_legacy_default_and_validates_configuration(self):
        default = graph.prepare_graph_bindings(self.bindings(), [{}, {}, {}])
        self.assertTrue(all(binding["route_samples"] == 1 for binding in default))
        explicit = graph.prepare_graph_bindings(self.bindings(), [{"route_samples": 1}] * 3)
        self.assertEqual(graph.build_routes(default, 8, 16), graph.build_routes(explicit, 8, 16))
        for value in (0, 9, 2.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "route_samples"):
                graph.prepare_graph_bindings(self.bindings(), [{"route_samples": value}] * 3)
        with self.assertRaisesRegex(ValueError, "nearest"):
            graph.prepare_graph_bindings(self.bindings(), [{"route_samples": 4}] * 3)
        with self.assertRaisesRegex(ValueError, "share"):
            graph.prepare_graph_bindings(self.bindings(), [{"route_samples": 4, "overlap_mode": "nearest"},
                                                          {"route_samples": 2, "overlap_mode": "nearest"},
                                                          {"route_samples": 4, "overlap_mode": "nearest"}])

    def test_cross_attention_is_bounded_and_background_is_unchanged(self):
        q, k, v, options = self.case()
        result = graph.graph_cross_attention(q, k, v, options, attention)
        self.assertEqual(result.dtype, q.dtype)
        self.assertGreaterEqual(result.min().item(), 2)
        self.assertLessEqual(result.max().item(), 20)
        background = graph.build_routes(self.bindings(), 8, 16)["background"]
        torch.testing.assert_close(result[:, list(background)], torch.full((2, len(background), 4), 2.0, dtype=q.dtype))
        self.assertTrue(torch.equal(v[:, :2], torch.full_like(v[:, :2], 2)))

    def test_grouped_contexts_match_separate_contexts_and_reduce_attention_calls(self):
        for dtype in (torch.float32, torch.float64):
            for mode in ("plain", "independent", "target"):
                for overlap in ("blend", "nearest"):
                    with self.subTest(dtype=dtype, mode=mode, overlap=overlap):
                        torch.manual_seed(61)
                        q, _, _, options = self.case()
                        q = torch.randn(q.shape, dtype=dtype)
                        k = torch.randn(2, 6, 4, dtype=dtype)
                        v = torch.randn_like(k)
                        bindings = options["bone_prompt"]["bindings"]
                        options["bone_prompt"]["bone_tokens"] = 4
                        for i, binding in enumerate(bindings):
                            binding.update(start=0, end=2, overlap_mode=overlap,
                                           token_bias=math.log(4 if i < 2 else 8),
                                           token_bias_indices=[0] if i < 2 else [1],
                                           strength=(0.2, 0.65, 0.8)[i],
                                           gate=q.new_tensor([1, 0]).reshape(2, 1, 1))
                            if mode != "plain":
                                binding.update(reference_start=2, reference_end=4,
                                               reference_attention=mode, reference_token_bias=math.log(2),
                                               reference_token_bias_indices=[1], delta_scale=(0.5, 2, 1.2)[i])
                        calls = []

                        def counted_attention(*args, **kwargs):
                            calls.append(args[0].shape[1])
                            return attention(*args, **kwargs)

                        actual = graph.graph_cross_attention(q, k, v, options, counted_attention)
                        grouped_calls = len(calls)
                        split = deepcopy(options)
                        split["bone_prompt"]["route_cache"] = {}
                        split["bone_prompt"]["bone_tokens"] = 12
                        for i, binding in enumerate(split["bone_prompt"]["bindings"]):
                            binding.update(start=4 * i, end=4 * i + 2)
                            if mode != "plain":
                                binding.update(reference_start=4 * i + 2, reference_end=4 * i + 4)
                        split_k = torch.cat([k[:, :2], *[k[:, 2:] for _ in bindings]], dim=1)
                        split_v = torch.cat([v[:, :2], *[v[:, 2:] for _ in bindings]], dim=1)
                        calls.clear()
                        expected = graph.graph_cross_attention(q, split_k, split_v, split, counted_attention)
                        torch.testing.assert_close(actual, expected)
                        self.assertEqual(grouped_calls, 4 if mode == "independent" else 3)
                        self.assertEqual(len(calls), 7 if mode == "independent" else 4)
                        torch.testing.assert_close(actual[1], attention(q, k[:, :2], v[:, :2], 2)[1], rtol=0, atol=0)

    def test_foreign_context_cannot_change_another_person_bone(self):
        q, k, v, options = self.case()
        expected = graph.graph_cross_attention(q, k, v, options, attention)
        changed = v.clone()
        changed[:, 4] = 1000
        actual = graph.graph_cross_attention(q, k, changed, options, attention)
        plan = graph.build_routes(self.bindings(), 8, 16)
        indices = plan["owned"][0] + plan["owned"][1]
        torch.testing.assert_close(actual[:, indices], expected[:, indices], rtol=0, atol=0)

    def test_overlapping_people_are_assigned_to_one_person(self):
        bindings = self.bindings()
        bindings[2]["points"] = bindings[0]["points"]
        plan = graph.build_routes(bindings, 8, 16)
        self.assertFalse(set(plan["spatial"][0][0]).intersection(plan["spatial"][2][0]))

    def test_nearest_overlap_routes_each_cell_to_its_owning_bone(self):
        bindings = self.bindings()
        blended = graph.build_routes(bindings, 8, 16)
        self.assertTrue(set(blended["spatial"][0][0]).intersection(blended["spatial"][1][0]))
        for binding in bindings:
            binding["overlap_mode"] = "nearest"
        plan = graph.build_routes(bindings, 8, 16)
        reversed_plan = graph.build_routes(bindings[::-1], 8, 16)
        self.assertEqual(plan["background"], blended["background"])
        self.assertEqual(plan["owned"], blended["owned"])
        for index, (indices, weights) in enumerate(plan["spatial"]):
            self.assertEqual(list(indices), plan["owned"][index])
            self.assertEqual(plan["spatial"][index], reversed_plan["spatial"][2 - index])
            original_weights = dict(zip(*blended["spatial"][index]))
            self.assertEqual(weights, tuple(original_weights[cell] for cell in indices))

    def test_nearest_overlap_blocks_direct_context_leak_from_same_person_bone(self):
        for mode in ("blend", "nearest"):
            with self.subTest(mode=mode):
                q, k, v, options = self.case()
                bindings = options["bone_prompt"]["bindings"]
                for binding in bindings:
                    binding["overlap_mode"] = mode
                expected = graph.graph_cross_attention(q, k, v, options, attention)
                changed = v.clone()
                changed[:, 3] = 1000
                actual = graph.graph_cross_attention(q, k, changed, options, attention)
                protected = graph.build_routes(bindings, 8, 16)["owned"][0]
                if mode == "nearest":
                    torch.testing.assert_close(actual[:, protected], expected[:, protected], rtol=0, atol=0)
                else:
                    self.assertFalse(torch.equal(actual[:, protected], expected[:, protected]))

    def test_nearest_overlap_ignores_zero_strength_competitors(self):
        q, k, v, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["overlap_mode"] = "nearest"
        bindings[1]["strength"] = 0
        actual = graph.graph_cross_attention(q, k, v, options, attention)
        bindings[1]["points"] = ((0.7, 0.9), (0.9, 0.9))
        options["bone_prompt"]["route_cache"] = {}
        expected = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_nearest_overlap_preserves_coverage_for_existing_ten_poses(self):
        research = ROOT.parents[2] / "other_scripts/research"
        workflow = json.loads((research / "workflows/06_pony_v6_openpose_quality_refined.api.json").read_text())
        config = json.loads(workflow["18"]["inputs"]["bindings_json"])
        for source in config:
            source["overlap_mode"] = "blend"
        for pose_path in sorted((research / "assets/14_pose100").glob("*.json")):
            pose = json.loads(pose_path.read_text())
            for size in (32, 64, 128):
                with self.subTest(pose=pose_path.name, grid=size):
                    bindings = graph.prepare_graph_bindings(core.resolve_bindings(pose, config, 16, 0.1), config)
                    blended = graph.build_routes(bindings, size, size)
                    for binding in bindings:
                        binding["overlap_mode"] = "nearest"
                    nearest = graph.build_routes(bindings, size, size)
                    self.assertEqual(nearest["background"], blended["background"])
                    self.assertEqual(nearest["owned"], blended["owned"])
                    for before, (indices, _) in zip(blended["spatial"], nearest["spatial"]):
                        if before[0]:
                            self.assertTrue(indices)
                    routed = [index for indices, _ in nearest["spatial"] for index in indices]
                    self.assertEqual(len(routed), len(set(routed)))
                    self.assertEqual(len(routed) + len(nearest["background"]), size * size)

    def test_token_bias_uses_softmax_prior_and_keeps_query_dependence(self):
        q, k, v, options = self.case()
        binding = options["bone_prompt"]["bindings"][0]
        options["bone_prompt"]["bindings"] = [binding]
        options["bone_prompt"]["bone_tokens"] = 2
        binding["end"] = 2
        k, v = k[:, :4].clone(), v[:, :4].clone()
        v[:, 2], v[:, 3] = 6, 0
        unbiased = graph.graph_cross_attention(q, k, v, options, attention)
        binding.update(token_bias=0, token_bias_indices=[0])
        torch.testing.assert_close(graph.graph_cross_attention(q, k, v, options, attention),
                                   unbiased, rtol=0, atol=0)
        binding["token_bias"] = math.log(4)
        biased = graph.graph_cross_attention(q, k, v, options, attention)
        # Native scene=2, unbiased local=3, biased local=(4*6+0)/5=4.8.
        torch.testing.assert_close(biased, 2 + 2.8 * (unbiased - 2))
        self.assertGreater(biased.max().item(), unbiased.max().item())
        self.assertGreaterEqual(biased.min().item(), 2)
        self.assertLessEqual(biased.max().item(), 6)
        k[:, 2], k[:, 3] = 1, -1
        varied = graph.graph_cross_attention(torch.ones_like(q), k, v, options, attention)
        self.assertFalse(torch.equal(varied, biased))
        background = list(graph.build_routes([binding], 8, 16)["background"])
        torch.testing.assert_close(biased[:, background], unbiased[:, background], rtol=0, atol=0)

    def test_full_local_self_attention_blocks_foreign_bone_copy(self):
        q, _, _, options = self.case()
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        plan = graph.build_routes(self.bindings(), 8, 16)
        v[:, plan["owned"][2]] = 100
        result = graph.graph_self_attention(q, k, v, options, attention)
        protected = plan["owned"][0] + plan["owned"][1]
        torch.testing.assert_close(result[:, protected], torch.zeros_like(result[:, protected]), rtol=0, atol=0)
        self.assertGreater(result[:, plan["owned"][2]].max().item(), 0)

    def person_case(self):
        q, _, _, options = self.case()
        for binding in options["bone_prompt"]["bindings"]:
            binding.update(self_attention_scope="person", person_bounds=(0.03, 0.1, 0.48, 0.85)
                           if binding["person"] == 0 else (0.62, 0.1, 0.97, 0.85))
            binding["person_segments"] = ((0.08, 0.25, 0.45, 0.25), (0.25, 0.25, 0.25, 0.8)) if binding["person"] == 0 else (
                (0.65, 0.25, 0.9, 0.25), (0.75, 0.25, 0.75, 0.8))
            binding["person_torso"] = ()
        return q, options

    def test_person_bounds_include_unbound_visible_joints_and_ignore_missing_face(self):
        flat = [0.0] * 54
        for joint, x, y in ((2, 20, 30), (3, 30, 40), (4, 40, 50), (10, 25, 180)):
            flat[joint * 3:joint * 3 + 3] = [x, y, 1]
        bindings = [{"person": 0}]
        graph.attach_person_geometry(bindings, {"canvas_width": 100, "canvas_height": 200,
                                             "people": [{"pose_keypoints_2d": flat}]}, 0.1)
        self.assertEqual(bindings[0]["person_bounds"], (0.2, 0.15, 0.4, 0.9))
        self.assertIn((0.3, 0.2, 0.4, 0.25), bindings[0]["person_segments"])

    def test_target_person_read_protects_unbound_visible_person(self):
        q, _, _, options = self.case()
        binding = options["bone_prompt"]["bindings"][0]
        binding.update(self_attention_scope="target_person_read", isolate_self_attention=True, radius=0.08)
        options["bone_prompt"]["bindings"] = [binding]
        left, right = [0.0] * 54, [0.0] * 54
        for joint, x, y in ((2, 8, 25), (3, 25, 25), (4, 45, 25)):
            left[joint * 3:joint * 3 + 3] = [x, y, 1]
        for joint, x, y in ((6, 65, 25), (7, 90, 25)):
            right[joint * 3:joint * 3 + 3] = [x, y, 1]
        pose = {"canvas_width": 100, "canvas_height": 100,
                "people": [{"pose_keypoints_2d": left}, {"pose_keypoints_2d": right}]}
        graph.attach_person_geometry([binding], pose, 0.1, include_unbound=True)
        groups = graph.build_person_regions([binding], 8, 16)
        self.assertTrue(groups[1])
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        v[:, groups[1]] = 10
        target = graph.build_routes([binding], 8, 16)["owned"][0]
        result = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(result[:, target], torch.zeros_like(result[:, target]))
        binding.pop("unbound_person_geometry")
        options["bone_prompt"]["route_cache"] = {}
        unprotected = graph.graph_self_attention(q, k, v, options, attention)
        self.assertGreater(unprotected[:, target].min().item(), 0)
        partial = [0.0] * 54
        partial[7 * 3:7 * 3 + 3] = [82, 18.75, 1]
        pose["people"][1]["pose_keypoints_2d"] = partial
        graph.attach_person_geometry([binding], pose, 0.1, include_unbound=True)
        partial_groups = graph.build_person_regions([binding], 8, 16)
        self.assertTrue(partial_groups[1])
        self.assertTrue(set(partial_groups[1]).issubset(set(range(128)) - set(partial_groups[-1])))

    def test_person_regions_cover_every_cell_and_do_not_depend_on_binding_order(self):
        _, options = self.person_case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["person_bounds"] = (0.2, 0.1, 0.8, 0.85)
        groups = graph.build_person_regions(bindings, 8, 16)
        self.assertEqual(groups, graph.build_person_regions(bindings[::-1], 8, 16))
        indices = [index for group in groups for index in group]
        self.assertEqual(sorted(indices), list(range(128)))
        self.assertEqual(len(indices), len(set(indices)))
        self.assertTrue(all(groups))

    def test_person_attention_blocks_other_people_and_background_but_keeps_body_context(self):
        q, options = self.person_case()
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        groups = graph.build_person_regions(options["bone_prompt"]["bindings"], 8, 16)
        v[:, groups[0]] = 3
        v[:, groups[1]] = 7
        v[:, groups[2]] = 11
        expected = graph.graph_self_attention(q, k, v, options, attention)
        for group in groups[:2]:
            torch.testing.assert_close(expected[:, group], v[:, group], rtol=0, atol=1e-12)
        torch.testing.assert_close(expected[:, groups[2]], attention(q, k, v, 2)[:, groups[2]], rtol=0, atol=0)
        changed = v.clone()
        changed[:, groups[1] + groups[2]] += 100
        actual = graph.graph_self_attention(q, k, changed, options, attention)
        torch.testing.assert_close(actual[:, groups[0]], expected[:, groups[0]], rtol=0, atol=0)
        # A body cell outside the prompted arm still contributes to that person's arm queries.
        tubes = graph.build_routes(options["bone_prompt"]["bindings"], 8, 16)["owned"]
        body_cell = next(index for index in groups[0] if index not in tubes[0] + tubes[1])
        changed = v.clone()
        changed[:, body_cell] += 100
        actual = graph.graph_self_attention(q, k, changed, options, attention)
        self.assertGreater(actual[:, tubes[0]].min().item(), expected[:, tubes[0]].max().item())
        torch.testing.assert_close(actual[:, groups[1]], expected[:, groups[1]], rtol=0, atol=0)

    def test_person_regions_use_full_skeleton_and_torso_without_claiming_box_background(self):
        _, options = self.person_case()
        bindings = options["bone_prompt"]["bindings"]
        torso = ((0.15, 0.3), (0.35, 0.3), (0.35, 0.6), (0.15, 0.6))
        for binding in bindings[:2]:
            binding["person_torso"] = torso
        groups = graph.build_person_regions(bindings, 40, 40)
        self.assertIn(19 * 40 + 9, groups[0])  # Interior of the filled torso, away from the arm.
        self.assertIn(28 * 40 + 16, groups[-1])  # Air inside the person bounding box stays background.
        changed_prompt = [{**bindings[0], "points": ((0.1, 0.2), (0.2, 0.2))}, bindings[2]]
        self.assertEqual(graph.build_person_regions(changed_prompt, 40, 40), groups)

    def test_person_attention_respects_strength_batch_gate_and_half_precision(self):
        for dtype in (torch.float64, torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                q, options = self.person_case()
                q = q.to(dtype)
                k, v = torch.zeros_like(q), torch.randn_like(q)
                native = attention(q, k, v, 2)
                isolated = graph.graph_self_attention(q, k, v, options, attention)
                for binding in options["bone_prompt"]["bindings"]:
                    binding.update(self_attention_strength=0.25, gate=q.new_tensor([0, 1]).reshape(2, 1, 1))
                actual = graph.graph_self_attention(q, k, v, options, attention)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual[0], native[0], rtol=0, atol=0)
                torch.testing.assert_close(actual[1], native[1] + 0.25 * (isolated[1] - native[1]))
                for binding in options["bone_prompt"]["bindings"]:
                    binding["self_attention_strength"] = 0
                torch.testing.assert_close(graph.graph_self_attention(q, k, v, options, attention), native, rtol=0, atol=0)

    def test_person_scope_is_validated_and_legacy_default_is_preserved(self):
        legacy = graph.prepare_graph_bindings(self.bindings(), [{}, {}, {}])
        self.assertTrue(all(binding["self_attention_scope"] == "neighbors" for binding in legacy))
        prepared = graph.prepare_graph_bindings(self.bindings(), [{"self_attention_scope": "person"}] * 3)
        self.assertTrue(all(binding["self_attention_scope"] == "person" for binding in prepared))
        with self.assertRaisesRegex(ValueError, "share"):
            graph.prepare_graph_bindings(self.bindings(), [{"self_attention_scope": "person"}, {}, {}])

    def test_reference_contrast_calibrates_magnitude_and_preserves_native_scene(self):
        q, k, v, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding.update(overlap_mode="nearest", reference_start=2, reference_end=3,
                           reference_token_bias=0, reference_token_bias_indices=[], delta_scale=0.2)
        v[:, 2], v[:, 3], v[:, 4] = 4.1, 5, 4
        actual = graph.graph_cross_attention(q, k, v, options, attention)
        expected = q.new_full(q.shape, 2)
        routes = graph.build_routes(bindings, 8, 16)
        for binding, (indices, weights) in zip(bindings[:2], routes["spatial"][:2]):
            expected[:, list(indices)] += 0.4 * binding["strength"] * q.new_tensor(weights).reshape(1, -1, 1)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertLessEqual((actual - 2).abs().max().item(), 0.2 * 2 * 0.8)

    def test_reference_direct_mix_interpolates_contrast_and_direct_attention(self):
        q, k, v, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding.update(reference_start=2, reference_end=3, reference_token_bias=0,
                           reference_token_bias_indices=[], delta_scale=0.2)
        contrast = graph.graph_cross_attention(q, k, v, options, attention)
        for binding in bindings:
            binding["reference_direct_mix"] = 1.0
        direct_with_reference = graph.graph_cross_attention(q, k, v, options, attention)
        for binding in bindings:
            binding["reference_direct_mix"] = 0.5
        mixed = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(mixed, (contrast + direct_with_reference) / 2)
        for binding in bindings:
            binding["reference_direct_mix_value"] = torch.tensor([0.2, 0.8]).reshape(2, 1, 1)
        batch_mixed = graph.graph_cross_attention(q, k, v, options, attention)
        fraction = torch.tensor([0.2, 0.8]).reshape(2, 1, 1)
        torch.testing.assert_close(batch_mixed, contrast * (1 - fraction) + direct_with_reference * fraction)
        for binding in bindings:
            binding.pop("reference_start")
        direct = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(direct, direct_with_reference)
        for config in ({"reference_direct_mix": 0.5},
                       {"reference_binding": [0, "right_forearm"], "reference_direct_mix": 1.1}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "reference_direct_mix"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])

    def test_reference_direct_mix_supports_target_reference(self):
        q, k, v, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding.update(reference_start=2, reference_end=3, reference_attention="target",
                           reference_delta_tokens=[0], reference_delta_normalization="selected", delta_scale=0.2)
        contrast = graph.graph_cross_attention(q, k, v, options, attention)
        for binding in bindings:
            binding["reference_direct_mix"] = 1.0
        direct_with_reference = graph.graph_cross_attention(q, k, v, options, attention)
        for binding in bindings:
            binding["reference_direct_mix"] = 0.5
        mixed = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(mixed, (contrast + direct_with_reference) / 2)
        for binding in bindings:
            binding.pop("reference_start")
            binding.pop("reference_attention")
        direct = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(direct, direct_with_reference)

    def test_reference_mix_schedule_requires_reference_and_window(self):
        for config in ({"reference_direct_mix_end": 0.2},
                       {"reference_binding": [0, "right_forearm"], "reference_direct_mix_end": 0.2},
                       {"reference_binding": [0, "right_forearm"], "reference_direct_mix_end": 2,
                        "cross_start_percent": 0, "cross_end_percent": 1}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "reference_direct_mix_end"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])

    def test_reference_contrast_zero_difference_zero_scale_and_zero_scene_are_finite(self):
        for mode in ("same", "zero_scale", "zero_scene"):
            with self.subTest(mode=mode):
                q, k, v, options = self.case()
                for binding in options["bone_prompt"]["bindings"]:
                    binding.update(reference_start=2, reference_end=3, reference_token_bias=0,
                                   reference_token_bias_indices=[], delta_scale=0 if mode == "zero_scale" else 0.5)
                if mode == "same":
                    v[:, 2:] = 4
                if mode == "zero_scene":
                    v[:, :2] = 0
                actual = graph.graph_cross_attention(q, k, v, options, attention)
                expected = torch.zeros_like(actual) if mode == "zero_scene" else torch.full_like(actual, 2)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_reference_contrast_caps_gain_for_tiny_differences(self):
        q, k, v, options = self.case()
        for binding in options["bone_prompt"]["bindings"]:
            binding.update(reference_start=2, reference_end=3, reference_token_bias=0,
                           reference_token_bias_indices=[], delta_scale=1)
        v[:, 2:4], v[:, 4] = 4.001, 4
        actual = graph.graph_cross_attention(q, k, v, options, attention)
        self.assertGreater((actual - 2).max().item(), 0)
        self.assertLessEqual((actual - 2).abs().max().item(), 4 * 0.001 * 0.8 + 1e-12)
        for binding in options["bone_prompt"]["bindings"]:
            binding["delta_gain_limit"] = 16
        boosted = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(boosted - 2, 4 * (actual - 2))
        self.assertLessEqual((boosted - 2).abs().max().item(), 2 * 0.8)

    def test_delta_gain_limit_requires_reference_and_positive_finite_value(self):
        for config in ({"delta_gain_limit": 2},
                       {"reference_binding": [0, "right_forearm"], "delta_gain_limit": 0},
                       {"reference_binding": [0, "right_forearm"], "delta_gain_limit": float("inf")}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "delta_gain_limit"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])

    def test_half_precision_rms_does_not_underflow_or_overflow(self):
        for dtype in (torch.float16, torch.bfloat16):
            for value in (0.0001, 1000.0):
                with self.subTest(dtype=dtype, value=value):
                    values = torch.full((1, 4), value, dtype=dtype)
                    result = graph._rms(values)
                    torch.testing.assert_close(result, values.float().abs().mean(-1, keepdim=True))
                    self.assertTrue(torch.isfinite(result).all())
        q, k, v, options = self.case()
        q, k, v = q.half(), k.half(), v.half()
        v[:, :2], v[:, 2:4], v[:, 4] = 0.001, 0.0001, 0
        for binding in options["bone_prompt"]["bindings"]:
            binding.update(reference_start=2, reference_end=3, reference_token_bias=0,
                           reference_token_bias_indices=[], delta_scale=0.1)
        actual = graph.graph_cross_attention(q, k, v, options, attention)
        difference = (actual.float() - float(v[0, 0, 0])).abs()
        self.assertGreater(difference.max().item(), 0)
        self.assertLessEqual(difference.max().item(), 0.000101)
        self.assertEqual(actual.dtype, torch.float16)

    def test_target_reference_attention_ignores_reference_keys_but_responds_to_target_queries(self):
        q, k, v, options = self.case()
        binding = options["bone_prompt"]["bindings"][0]
        options["bone_prompt"].update(bindings=[binding], bone_tokens=4)
        binding.update(start=0, end=2, reference_start=2, reference_end=4,
                       reference_attention="target", reference_token_bias=0,
                       reference_token_bias_indices=[], delta_scale=10)
        k = q.new_zeros((2, 6, 4))
        v = k.clone()
        v[:, :2] = 2
        v[:, 2], v[:, 3], v[:, 4], v[:, 5] = 4, 6, 3, 7
        # Equal target weights cancel the opposite +1/-1 value differences,
        # even when reference keys would strongly prefer the first token.
        k[:, 2], k[:, 3], k[:, 4], k[:, 5] = 1, -1, 100, -100
        zero_query = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(zero_query, torch.full_like(q, 2), rtol=0, atol=0)
        actual = graph.graph_cross_attention(torch.ones_like(q), k, v, options, attention)
        changed = k.clone()
        changed[:, 4:] *= -1
        torch.testing.assert_close(graph.graph_cross_attention(torch.ones_like(q), changed, v, options, attention),
                                   actual, rtol=0, atol=0)
        self.assertGreater(actual.max().item(), 2)
        self.assertLessEqual((actual - 2).abs().max().item(), 4 * binding["strength"])
        torch.testing.assert_close(graph.graph_cross_attention(-torch.ones_like(q), k, v, options, attention),
                                   4 - actual)
        binding["reference_attention"] = "independent"
        independent = graph.graph_cross_attention(torch.ones_like(q), k, v, options, attention)
        self.assertFalse(torch.equal(actual, independent))
        binding["reference_attention"] = "target"
        v[:, 4:] = v[:, 2:4]
        torch.testing.assert_close(graph.graph_cross_attention(torch.ones_like(q), k, v, options, attention),
                                   torch.full_like(q, 2), rtol=0, atol=0)

    def test_target_reference_delta_can_select_value_tokens(self):
        q, _, _, options = self.case()
        binding = options["bone_prompt"]["bindings"][0]
        options["bone_prompt"].update(bindings=[binding], bone_tokens=4)
        binding.update(start=0, end=2, reference_start=2, reference_end=4,
                       reference_attention="target", reference_delta_tokens=[0], delta_scale=10)
        k = q.new_zeros((2, 6, 4))
        v = k.clone()
        v[:, :2] = 2
        v[:, 2], v[:, 3], v[:, 4], v[:, 5] = 4, 6, 3, 7
        selected = graph.graph_cross_attention(q, k, v, options, attention)
        self.assertGreater(selected.max().item(), 2)
        changed = v.clone()
        changed[:, 3], changed[:, 5] = 100, -100
        torch.testing.assert_close(graph.graph_cross_attention(q, k, changed, options, attention), selected)
        changed[:, 2] += 1
        self.assertGreater(graph.graph_cross_attention(q, k, changed, options, attention).max().item(), selected.max().item())
        binding["reference_delta_normalization"] = "selected"
        normalized = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(normalized - 2, 2 * (selected - 2))
        altered_keys = k.clone()
        altered_keys[:, 3] = 100
        torch.testing.assert_close(graph.graph_cross_attention(torch.ones_like(q), altered_keys, v, options, attention),
                                   graph.graph_cross_attention(torch.ones_like(q), k, v, options, attention))

    def test_reference_delta_tokens_require_valid_target_reference(self):
        for config in ({"reference_delta_tokens": [0]},
                       {"reference_binding": [0, "right_forearm"], "reference_delta_tokens": [0]},
                       {"reference_binding": [0, "right_forearm"], "reference_attention": "target", "reference_delta_tokens": []},
                       {"reference_binding": [0, "right_forearm"], "reference_attention": "target", "reference_delta_tokens": [1, 1]}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "reference_delta_tokens"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])
        with self.assertRaisesRegex(ValueError, "reference_delta_normalization"):
            graph.prepare_graph_bindings(self.bindings(), [{"reference_delta_normalization": "selected"}, {}, {}])

    def test_reference_baseline_uses_selected_reference_tokens(self):
        q, _, _, options = self.case()
        binding = options["bone_prompt"]["bindings"][0]
        options["bone_prompt"].update(bindings=[binding], bone_tokens=4)
        binding.update(start=0, end=2, reference_start=2, reference_end=4,
                       reference_attention="target", reference_delta_tokens=[0],
                       reference_delta_normalization="selected", reference_baseline_tokens=[0], delta_scale=10)
        k = q.new_zeros((2, 6, 4))
        v = k.clone()
        v[:, :2] = 2
        v[:, 2], v[:, 3], v[:, 4], v[:, 5] = 4, 6, 3, 7
        output = graph.graph_cross_attention(q, k, v, options, attention)
        changed = v.clone()
        changed[:, 5] = 100
        torch.testing.assert_close(graph.graph_cross_attention(q, k, changed, options, attention), output)
        changed[:, 4] = 4
        torch.testing.assert_close(graph.graph_cross_attention(q, k, changed, options, attention), torch.full_like(q, 2))
        for config in ({"reference_baseline_tokens": [0]},
                       {"reference_binding": [0, "right_forearm"], "reference_baseline_tokens": [0]},
                       {"reference_binding": [0, "right_forearm"], "reference_attention": "target", "reference_baseline_tokens": []}):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "reference_baseline_tokens"):
                graph.prepare_graph_bindings(self.bindings(), [config, {}, {}])

    def test_reference_baseline_supports_different_context_lengths(self):
        q, _, _, options = self.case()
        binding = options["bone_prompt"]["bindings"][0]
        options["bone_prompt"].update(bindings=[binding], bone_tokens=5)
        binding.update(start=0, end=2, reference_start=2, reference_end=5,
                       reference_attention="target", reference_delta_tokens=[0],
                       reference_delta_normalization="selected", reference_baseline_tokens=[0, 2], delta_scale=10)
        k = q.new_zeros((2, 7, 4))
        v = k.clone()
        v[:, :2] = 2
        v[:, 2], v[:, 4], v[:, 6] = 4, 2, 4
        output = graph.graph_cross_attention(q, k, v, options, attention)
        self.assertGreater(output.max().item(), 2)
        v[:, 4], v[:, 6] = 4, 4
        torch.testing.assert_close(graph.graph_cross_attention(q, k, v, options, attention), torch.full_like(q, 2))

    def test_soft_self_attention_preserves_background_and_blends_with_native(self):
        q, _, _, options = self.case()
        k, v = torch.randn_like(q), torch.randn_like(q)
        native = attention(q, k, v, 2)
        routed = graph.graph_self_attention(q, k, v, options, attention)
        for binding in options["bone_prompt"]["bindings"]:
            binding["self_attention_strength"] = 0.125
        actual = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(actual, native + 0.125 * (routed - native))
        background = list(graph.build_routes(self.bindings(), 8, 16)["background"])
        torch.testing.assert_close(actual[:, background], native[:, background], rtol=0, atol=0)
        for binding in options["bone_prompt"]["bindings"]:
            binding["self_attention_strength"] = 0
        torch.testing.assert_close(graph.graph_self_attention(q, k, v, options, attention), native, rtol=0, atol=0)

    def test_target_self_attention_blocks_direct_transfer_and_preserves_other_context(self):
        q, _, _, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["self_attention_scope"] = "target"
        bindings[0]["isolate_self_attention"] = True
        routes = graph.build_routes(bindings, 8, 16)
        target = routes["owned"][0]
        other = routes["owned"][1]
        self.assertTrue(target and other)
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        v[:, target] = 10
        output = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(output[:, target], torch.full_like(output[:, target], 10))
        torch.testing.assert_close(output[:, other], torch.zeros_like(output[:, other]))
        bindings[0]["self_attention_strength"] = 0.25
        blended = graph.graph_self_attention(q, k, v, options, attention)
        native = attention(q, k, v, 2)
        torch.testing.assert_close(blended, native + 0.25 * (output - native))
        bindings[0]["self_attention_strength"] = 1
        v[:, target] = 0
        v[:, other] = 10
        output = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(output[:, target], torch.zeros_like(output[:, target]))
        self.assertGreater(output[:, list(routes["background"])].max().item(), 0)
        bindings[1]["isolate_self_attention"] = True
        output = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(output[:, target], torch.zeros_like(output[:, target]))
        torch.testing.assert_close(output[:, other], torch.full_like(output[:, other], 10))
        torch.testing.assert_close(output[:, list(routes["background"])],
                                   torch.zeros_like(output[:, list(routes["background"])]))
        bindings[0]["isolate_self_attention"] = False
        bindings[1]["isolate_self_attention"] = False
        torch.testing.assert_close(graph.graph_self_attention(q, k, v, options, attention),
                                   attention(q, k, v, 2))

    def test_target_isolation_configuration(self):
        config = [{"self_attention_scope": "target", "isolate_self_attention": i == 0}
                  for i in range(3)]
        prepared = graph.prepare_graph_bindings(self.bindings(), config)
        self.assertEqual([binding["isolate_self_attention"] for binding in prepared], [True, False, False])
        config[0]["isolate_self_attention"] = 1
        with self.assertRaisesRegex(ValueError, "isolate_self_attention"):
            graph.prepare_graph_bindings(self.bindings(), config)

    def test_target_read_blocks_outgoing_values_but_keeps_target_context(self):
        q, _, _, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["self_attention_scope"] = "target_read"
        bindings[0]["isolate_self_attention"] = True
        routes = graph.build_routes(bindings, 8, 16)
        target = routes["owned"][0]
        rest = routes["owned"][1] + list(routes["background"])
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        v[:, target] = 10
        native = attention(q, k, v, 2)
        output = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(output[:, target], native[:, target])
        torch.testing.assert_close(output[:, rest], torch.zeros_like(output[:, rest]))
        v[:, target] = 0
        v[:, routes["owned"][1]] = 10
        output = graph.graph_self_attention(q, k, v, options, attention)
        self.assertGreater(output[:, target].min().item(), 0)

    def test_target_person_read_excludes_other_person_but_keeps_own_context(self):
        q, _, _, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["self_attention_scope"] = "target_person_read"
        bindings[0]["isolate_self_attention"] = True
        routes = graph.build_routes(bindings, 8, 16)
        own = [i for i in range(128) if i % 16 < 8]
        other = [i for i in range(128) if i % 16 >= 8]
        routes["person_groups"] = [own, other, []]
        options["bone_prompt"]["route_cache"] = {(8, 16): routes}
        target = routes["owned"][0]
        self.assertTrue(set(target).issubset(own))
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        v[:, other] = 10
        output = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(output[:, target], torch.zeros_like(output[:, target]))
        v[:, other] = 0
        v[:, routes["owned"][1]] = 10
        output = graph.graph_self_attention(q, k, v, options, attention)
        self.assertGreater(output[:, target].min().item(), 0)

    def test_target_person_read_can_exclude_background_per_binding(self):
        q, _, _, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["self_attention_scope"] = "target_person_read"
        bindings[0]["isolate_self_attention"] = True
        routes = graph.build_routes(bindings, 8, 16)
        own = [i for i in range(128) if i % 16 < 6]
        other = [i for i in range(128) if i % 16 >= 10]
        background = [i for i in range(128) if 6 <= i % 16 < 10]
        routes["person_groups"] = [own, other, background]
        options["bone_prompt"]["route_cache"] = {(8, 16): routes}
        target = routes["owned"][0]
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        v[:, background] = 10
        self.assertGreater(graph.graph_self_attention(q, k, v, options, attention)[:, target].min().item(), 0)
        bindings[0]["person_read_background"] = False
        torch.testing.assert_close(graph.graph_self_attention(q, k, v, options, attention)[:, target],
                                   torch.zeros_like(q[:, target]))
        with self.assertRaisesRegex(ValueError, "person_read_background"):
            graph.prepare_graph_bindings(self.bindings(), [{"person_read_background": 1}, {}, {}])

    def test_isolation_threshold_limits_protection_to_focused_owned_cells(self):
        q, _, _, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["self_attention_scope"] = "target_read"
        bindings[0].update(isolate_self_attention=True, focus_position=0.5, focus_sigma=0.2)
        routes = graph.build_routes(bindings, 8, 16)
        weights = dict(zip(*routes["spatial"][0]))
        eligible = [weights[i] for i in routes["owned"][0]]
        threshold = (min(eligible) + max(eligible)) / 2
        bindings[0]["isolation_min_weight"] = threshold
        selected = [i for i in routes["owned"][0] if weights[i] >= threshold]
        excluded = [i for i in routes["owned"][0] if weights[i] < threshold]
        self.assertTrue(selected and excluded)
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        v[:, selected] = 10
        output = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(output[:, excluded], torch.zeros_like(output[:, excluded]))
        v[:, selected], v[:, excluded] = 0, 10
        output = graph.graph_self_attention(q, k, v, options, attention)
        self.assertGreater(output[:, list(routes["background"])].min().item(), 0)

    def test_isolation_threshold_validation(self):
        for threshold in (-0.1, 1.1, float("nan")):
            with self.subTest(value=threshold), self.assertRaisesRegex(ValueError, "isolation_min_weight"):
                graph.prepare_graph_bindings(self.bindings(), [{"isolation_min_weight": threshold}, {}, {}])
    def test_partition_self_attention_blocks_copy_between_every_bone_and_background(self):
        q, _, _, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["self_attention_scope"] = "partition"
        plan = graph.build_routes(bindings, 8, 16)
        k, v = torch.zeros_like(q), torch.full_like(q, 3)
        for indices, value in zip(plan["owned"], (7, 11, 19)):
            v[:, indices] = value
        expected = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(expected, v, rtol=0, atol=1e-12)
        changed = v.clone()
        changed[:, plan["owned"][0]] += 100
        actual = graph.graph_self_attention(q, k, changed, options, attention)
        protected = plan["owned"][1] + plan["owned"][2] + list(plan["background"])
        torch.testing.assert_close(actual[:, protected], expected[:, protected], rtol=0, atol=1e-12)
        torch.testing.assert_close(actual[:, plan["owned"][0]], expected[:, plan["owned"][0]] + 100)

    def test_soft_partition_self_attention_blends_background_and_respects_batch_gate(self):
        q, _, _, options = self.case()
        bindings = options["bone_prompt"]["bindings"]
        for binding in bindings:
            binding["self_attention_scope"] = "partition"
        plan = graph.build_routes(bindings, 8, 16)
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        v[:, plan["owned"][0]] = 100
        native = attention(q, k, v, 2)
        partition = graph.graph_self_attention(q, k, v, options, attention)
        for binding in bindings:
            binding.update(self_attention_strength=0.25, gate=torch.tensor([False, True]).reshape(2, 1, 1))
        actual = graph.graph_self_attention(q, k, v, options, attention)
        torch.testing.assert_close(actual[0], native[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], native[1] + 0.25 * (partition[1] - native[1]))
        background = list(plan["background"])
        torch.testing.assert_close(actual[1, background], 0.75 * native[1, background])
        for binding in bindings:
            binding["self_attention_strength"] = 0
        torch.testing.assert_close(graph.graph_self_attention(q, k, v, options, attention), native, rtol=0, atol=0)

    def test_soft_self_attention_accepts_half_precision_with_batch_gate(self):
        q, _, _, options = self.case()
        q = q.to(torch.float16)
        k, v = torch.zeros_like(q), torch.randn_like(q)
        for binding in options["bone_prompt"]["bindings"]:
            binding.update(self_attention_scope="partition", self_attention_strength=0.05,
                           gate=torch.tensor([False, True]).reshape(2, 1, 1))
        result = graph.graph_self_attention(q, k, v, options, attention)
        self.assertEqual(result.dtype, q.dtype)
        native = attention(q, k, v, 2)
        torch.testing.assert_close(result[0], native[0], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(result).all())

    def test_inactive_batch_gate_matches_native_attention(self):
        q, k, v, options = self.case()
        for binding in options["bone_prompt"]["bindings"]:
            binding["gate"] = torch.tensor([False, True]).reshape(2, 1, 1)
        cross = graph.graph_cross_attention(q, k, v, options, attention)
        torch.testing.assert_close(cross[0], attention(q, k[:, :2], v[:, :2], 2)[0], rtol=0, atol=0)
        sk, sv = torch.randn_like(q), torch.randn_like(q)
        self_out = graph.graph_self_attention(q, sk, sv, options, attention)
        torch.testing.assert_close(self_out[0], attention(q, sk, sv, 2)[0], rtol=0, atol=0)

    def test_zero_strength_and_excluded_blocks_use_native_attention(self):
        for mode in ("zero", "block", "grid"):
            q, k, v, options = self.case()
            for binding in options["bone_prompt"]["bindings"]:
                if mode == "zero":
                    binding["strength"] = 0
                elif mode == "block":
                    binding["block_types"] = ["input"]
                else:
                    binding["min_grid_size"] = 16
            torch.testing.assert_close(graph.graph_cross_attention(q, k, v, options, attention),
                                       attention(q, k[:, :2], v[:, :2], 2), rtol=0, atol=0)
            sk, sv = torch.zeros_like(q), torch.randn_like(q)
            torch.testing.assert_close(graph.graph_self_attention(q, sk, sv, options, attention),
                                       attention(q, sk, sv, 2), rtol=0, atol=0)

    def test_graph_config_rejects_ambiguous_or_incompatible_settings(self):
        bindings = self.bindings()
        config = [{"radius": 0.02} for _ in bindings]
        prepared = graph.prepare_graph_bindings(bindings, config)
        self.assertTrue(all(binding["radius"] == 0.02 for binding in prepared))
        self.assertTrue(all(binding["overlap_mode"] == "blend" for binding in prepared))
        nearest = graph.prepare_graph_bindings(self.bindings(), [{"overlap_mode": "nearest"}] * 3)
        self.assertTrue(all(binding["overlap_mode"] == "nearest" for binding in nearest))
        for fields in ({"radius": 0}, {"radius": float("nan")}, {"reference_text": "neutral"},
                       {"attribute_strength": 1}, {"query_mode": "bone"},
                       {"self_attention_strength": -0.1}, {"self_attention_strength": float("nan")},
                       {"self_attention_scope": "unknown"},
                       {"overlap_mode": "unknown"}, {"token_bias": float("nan")},
                       {"token_bias": 2}, {"token_bias_indices": [1, 1]},
                       {"token_bias_indices": [-1]}, {"token_bias_indices": [True]},
                       {"reference_binding": [9, "right_torso"]}, {"reference_binding": []},
                       {"delta_scale": 0.5},
                       {"reference_attention": "target"},
                       {"reference_binding": [0, "right_forearm"], "reference_attention": "unknown"},
                       {"reference_binding": [0, "right_forearm"], "delta_scale": -1},
                       {"reference_binding": [0, "right_forearm"], "delta_scale": float("nan")}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                graph.prepare_graph_bindings(self.bindings(), [fields, {}, {}])
        for strength in (-0.1, 1.1):
            bindings = self.bindings()
            bindings[0]["strength"] = strength
            with self.assertRaisesRegex(ValueError, "blend fraction"):
                graph.prepare_graph_bindings(bindings, [{}, {}, {}])
        bindings = self.bindings()
        bindings[1]["start_percent"] = 0.5
        with self.assertRaisesRegex(ValueError, "share"):
            graph.prepare_graph_bindings(bindings, [{}, {}, {}])
        with self.assertRaisesRegex(ValueError, "share"):
            graph.prepare_graph_bindings(self.bindings(), [{"overlap_mode": "nearest"}, {}, {}])
        with self.assertRaisesRegex(ValueError, "share"):
            graph.prepare_graph_bindings(self.bindings(), [{"self_attention_scope": "partition"}, {}, {}])
        bindings = self.bindings()
        with self.assertRaisesRegex(ValueError, "unique"):
            graph.prepare_graph_bindings([bindings[0], bindings[0]], [{}, {}])

    def test_mode_selection_rejects_mixed_algorithms(self):
        pose = {"canvas_width": 1024, "canvas_height": 1024, "people": []}
        for modes in (("graph", "delta"), ("unknown",), ([],)):
            config = [{"person": 0, "bone": "right_forearm", "text": "red", "routing_mode": mode} for mode in modes]
            with self.subTest(modes=modes), self.assertRaisesRegex(ValueError, "routing_mode"):
                core.resolve_bindings(pose, config, 8, 0.1)


if __name__ == "__main__":
    unittest.main()
