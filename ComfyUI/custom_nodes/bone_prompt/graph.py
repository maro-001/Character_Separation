import math

import torch

from .core import BONES, _segment_projection

LIMB_CHAINS = {
    "right_arm": ("right_shoulder", "right_upper_arm", "right_forearm"),
    "left_arm": ("left_shoulder", "left_upper_arm", "left_forearm"),
    "right_leg": ("right_thigh", "right_shin"),
    "left_leg": ("left_thigh", "left_shin"),
}
HEAD_BONES = ("neck", "right_eye", "left_eye", "right_ear", "left_ear")
DISTAL_BONES = {"right_forearm", "left_forearm", "right_shin", "left_shin"}
BONE_TO_CHAIN = {bone: chain for chain, bones in LIMB_CHAINS.items() for bone in bones}
OPPOSITE_CHAIN = {
    "right_arm": "left_arm",
    "left_arm": "right_arm",
    "right_leg": "left_leg",
    "left_leg": "right_leg",
}


def resolve_bias_phrase(clip, text, phrase):
    """고유 텍스트 구문을 일치하는 SDXL CLIP 토큰 위치로 변환한다."""
    if not isinstance(phrase, str) or not phrase.strip():
        raise ValueError("token_bias_text must be a nonempty phrase.")
    full, part = clip.tokenize(text), clip.tokenize(phrase)
    matches = []
    for name in ("l", "g"):
        if name not in full or name not in part or len(full[name]) != 1 or len(part[name]) != 1:
            raise ValueError("token_bias_text requires single-block SDXL text in both encoders.")
        full_ids = [token[0] for token in full[name][0]]
        part_ids = [token[0] for token in part[name][0]]
        if not all(isinstance(token, int) for token in full_ids + part_ids):
            raise ValueError("token_bias_text does not support custom embedding tokens.")
        if 49407 not in full_ids or 49407 not in part_ids:
            raise ValueError("token_bias_text requires standard CLIP end tokens.")
        full_ids = full_ids[1:full_ids.index(49407)]
        part_ids = part_ids[1:part_ids.index(49407)]
        if not part_ids:
            raise ValueError("token_bias_text must contain at least one token.")
        starts = [i + 1 for i in range(len(full_ids) - len(part_ids) + 1)
                  if full_ids[i:i + len(part_ids)] == part_ids]
        if len(starts) != 1:
            raise ValueError("token_bias_text must occur exactly once in the full prompt.")
        matches.append(list(range(starts[0], starts[0] + len(part_ids))))
    if matches[0] != matches[1]:
        raise ValueError("token_bias_text must align in both SDXL encoders.")
    return matches[0]


def prepare_graph_bindings(bindings, config):
    identities = [(binding["person"], binding["bone"]) for binding in bindings]
    if len(set(identities)) != len(identities):
        raise ValueError("Graph routing requires a unique person/bone for each binding.")
    profiles = []
    for binding, source in zip(bindings, config):
        unsupported = {"reference_text", "reference_token_indices", "competition_strength",
                       "opposite_strength", "attribute_strength"}.intersection(source)
        if unsupported:
            raise ValueError(f"Graph routing uses direct text blending; remove {', '.join(sorted(unsupported))}.")
        if source.get("query_mode", "sample") != "sample":
            raise ValueError("Graph routing uses sample queries.")
        if "cross_start_percent" in source or "cross_end_percent" in source:
            cross_start = source.get("cross_start_percent", 0.0)
            cross_end = source.get("cross_end_percent", 1.0)
            if (not isinstance(cross_start, (int, float)) or not math.isfinite(cross_start)
                    or not isinstance(cross_end, (int, float)) or not math.isfinite(cross_end)
                    or not 0 <= cross_start < cross_end <= 1):
                raise ValueError("Graph cross_start_percent and cross_end_percent must define a window within 0..1.")
            binding["cross_start_percent"], binding["cross_end_percent"] = cross_start, cross_end
            fade = source.get("cross_fade", 0.0)
            if not isinstance(fade, (int, float)) or not math.isfinite(fade) or not 0 <= fade <= 0.5:
                raise ValueError("Graph cross_fade must be between 0 and 0.5.")
            binding["cross_fade"] = fade
        elif "cross_fade" in source:
            raise ValueError("Graph cross_fade requires a cross-attention time window.")
        if not 0 <= binding["strength"] <= 1:
            raise ValueError("Graph strength is a blend fraction between 0 and 1.")
        radius = source.get("radius", 0.018)
        if not isinstance(radius, (int, float)) or not math.isfinite(radius) or not 0 < radius <= 0.15:
            raise ValueError("Graph radius must be finite and between 0 (exclusive) and 0.15.")
        binding["radius"] = radius
        if "route_offset" in source:
            offset = source["route_offset"]
            if (not isinstance(offset, list) or len(offset) != 2
                    or any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 0.15
                           for value in offset)):
                raise ValueError("Graph route_offset must contain two finite offsets between -0.15 and 0.15.")
            binding["route_offset"] = tuple(offset)
        if "route_offset_local" in source:
            offset = source["route_offset_local"]
            if "route_offset" in source:
                raise ValueError("Graph route_offset_local cannot be combined with route_offset.")
            if (not isinstance(offset, list) or len(offset) != 2
                    or any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 2
                           for value in offset)):
                raise ValueError("Graph route_offset_local must contain two finite offsets between -2 and 2.")
            binding["route_offset_local"] = tuple(offset)
        joint_falloff = source.get("joint_falloff", 0.0)
        if not isinstance(joint_falloff, (int, float)) or not math.isfinite(joint_falloff) or not 0 <= joint_falloff <= 0.5:
            raise ValueError("Graph joint_falloff must be between 0 and 0.5.")
        binding["joint_falloff"] = joint_falloff
        route_min_weight = source.get("route_min_weight", 0.0)
        if not isinstance(route_min_weight, (int, float)) or not math.isfinite(route_min_weight) or not 0 <= route_min_weight <= 1:
            raise ValueError("Graph route_min_weight must be between 0 and 1.")
        binding["route_min_weight"] = route_min_weight
        if "focus_sigma" in source:
            sigma = source["focus_sigma"]
            position = source.get("focus_position", 0.5)
            if not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or not 0 < sigma <= 1:
                raise ValueError("Graph focus_sigma must be greater than 0 and at most 1.")
            if not isinstance(position, (int, float)) or not math.isfinite(position) or not 0 <= position <= 1:
                raise ValueError("Graph focus_position must be between 0 and 1.")
            gain = source.get("focus_gain", 1.0)
            if not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
                raise ValueError("Graph focus_gain must be finite and greater than 0.")
            binding["focus_sigma"], binding["focus_position"] = sigma, position
            binding["focus_gain"] = gain
            if "focus_side" in source:
                side = source["focus_side"]
                side_sigma = source.get("focus_side_sigma", 0.5)
                if not isinstance(side, (int, float)) or not math.isfinite(side) or not -1 <= side <= 1:
                    raise ValueError("Graph focus_side must be between -1 and 1.")
                if not isinstance(side_sigma, (int, float)) or not math.isfinite(side_sigma) or side_sigma <= 0:
                    raise ValueError("Graph focus_side_sigma must be finite and greater than 0.")
                binding["focus_side"], binding["focus_side_sigma"] = side, side_sigma
            elif "focus_side_sigma" in source:
                raise ValueError("Graph focus_side_sigma requires focus_side.")
        elif any(key in source for key in ("focus_position", "focus_gain", "focus_side", "focus_side_sigma")):
            raise ValueError("Graph focus options require focus_sigma.")
        content_focus = source.get("content_focus", False)
        if type(content_focus) is not bool:
            raise ValueError("Graph content_focus must be a boolean.")
        if content_focus and ("token_indices" in source or source.get("trim_padding", False)):
            raise ValueError("Graph content_focus cannot be combined with token_indices or trim_padding.")
        binding["content_focus"] = content_focus
        null_contrast = source.get("null_contrast", False)
        if type(null_contrast) is not bool:
            raise ValueError("Graph null_contrast must be a boolean.")
        if null_contrast and "reference_binding" in source:
            raise ValueError("Graph null_contrast cannot be combined with reference_binding.")
        binding["null_contrast"] = null_contrast
        auto_contrast = source.get("auto_contrast", False)
        if type(auto_contrast) is not bool:
            raise ValueError("Graph auto_contrast must be a boolean.")
        if auto_contrast and ("reference_binding" in source or null_contrast):
            raise ValueError("Graph auto_contrast cannot be combined with reference_binding or null_contrast.")
        if auto_contrast and ("token_indices" in source or source.get("trim_padding", False)):
            raise ValueError("Graph auto_contrast cannot be combined with token_indices or trim_padding.")
        binding["auto_contrast"] = auto_contrast
        self_contrast = source.get("self_contrast", False)
        if type(self_contrast) is not bool:
            raise ValueError("Graph self_contrast must be a boolean.")
        if self_contrast and ("reference_binding" in source or null_contrast or auto_contrast):
            raise ValueError("Graph self_contrast cannot be combined with reference_binding, null_contrast or auto_contrast.")
        if self_contrast and ("token_indices" in source or source.get("trim_padding", False) or content_focus):
            raise ValueError("Graph self_contrast cannot be combined with token selection, trim_padding or content_focus.")
        binding["self_contrast"] = self_contrast
        causal_contrast = source.get("causal_contrast", False)
        if type(causal_contrast) is not bool:
            raise ValueError("Graph causal_contrast must be a boolean.")
        if causal_contrast and ("reference_binding" in source or null_contrast or auto_contrast or self_contrast):
            raise ValueError("Graph causal_contrast cannot be combined with other reference contrast modes.")
        if causal_contrast and ("token_indices" in source or source.get("trim_padding", False) or content_focus):
            raise ValueError("Graph causal_contrast cannot be combined with token selection, trim_padding or content_focus.")
        binding["causal_contrast"] = causal_contrast
        if null_contrast or auto_contrast or self_contrast or causal_contrast:
            default_scale = 2.5 if auto_contrast else 2.0
            default_gain = 64.0 if causal_contrast else 4.0
            delta_scale = source.get("delta_scale", default_scale)
            if not isinstance(delta_scale, (int, float)) or not math.isfinite(delta_scale) or delta_scale < 0:
                raise ValueError("Graph delta_scale must be finite and nonnegative.")
            gain_limit = source.get("delta_gain_limit", default_gain)
            if not isinstance(gain_limit, (int, float)) or not math.isfinite(gain_limit) or gain_limit <= 0:
                raise ValueError("Graph delta_gain_limit must be finite and greater than 0.")
            binding["delta_scale"] = delta_scale
            binding["delta_gain_limit"] = gain_limit
        if self_contrast or causal_contrast:
            contrast_threshold = source.get("self_contrast_threshold", 0.5)
            if not isinstance(contrast_threshold, (int, float)) or not math.isfinite(contrast_threshold) or not 0 < contrast_threshold <= 1:
                raise ValueError("Graph self_contrast_threshold must be between 0 (exclusive) and 1.")
            binding["self_contrast_threshold"] = contrast_threshold
        if self_contrast:
            contrast_odds = source.get("self_contrast_odds", 2.5)
            if not isinstance(contrast_odds, (int, float)) or not math.isfinite(contrast_odds) or contrast_odds <= 0:
                raise ValueError("Graph self_contrast_odds must be finite and greater than 0.")
            binding["self_contrast_odds"] = contrast_odds
        if causal_contrast:
            causal_bias = source.get("causal_novel_bias", 1.1)
            if not isinstance(causal_bias, (int, float)) or not math.isfinite(causal_bias) or causal_bias < 0:
                raise ValueError("Graph causal_novel_bias must be finite and nonnegative.")
            binding["causal_novel_bias"] = causal_bias
        decoder_focus = source.get("decoder_focus", False)
        if type(decoder_focus) is not bool:
            raise ValueError("Graph decoder_focus must be a boolean.")
        binding["decoder_focus"] = decoder_focus
        anti_bleed = source.get("anti_bleed", False)
        if type(anti_bleed) is not bool:
            raise ValueError("Graph anti_bleed must be a boolean.")
        binding["anti_bleed"] = anti_bleed
        normalize_route_weights = source.get("normalize_route_weights", False)
        if type(normalize_route_weights) is not bool:
            raise ValueError("Graph normalize_route_weights must be a boolean.")
        binding["normalize_route_weights"] = normalize_route_weights
        pose_lock_percent = source.get("pose_lock_percent", 0.0)
        if not isinstance(pose_lock_percent, (int, float)) or not math.isfinite(pose_lock_percent) or not 0 <= pose_lock_percent < 1:
            raise ValueError("Graph pose_lock_percent must be between 0 and 1 (exclusive).")
        binding["pose_lock_percent"] = pose_lock_percent
        track_latent_limb = source.get("track_latent_limb", False)
        if type(track_latent_limb) is not bool:
            raise ValueError("Graph track_latent_limb must be a boolean.")
        binding["track_latent_limb"] = track_latent_limb
        route_samples = source.get("route_samples", 1)
        if type(route_samples) is not int or not 1 <= route_samples <= 8:
            raise ValueError("Graph route_samples must be an integer between 1 and 8.")
        binding["route_samples"] = route_samples
        self_strength = source.get("self_attention_strength", 0.12)
        if not isinstance(self_strength, (int, float)) or not math.isfinite(self_strength) or not 0 <= self_strength <= 1:
            raise ValueError("Graph self_attention_strength must be a blend fraction between 0 and 1.")
        binding["self_attention_strength"] = self_strength
        self_scope = source.get("self_attention_scope", "neighbors")
        if self_scope not in ("neighbors", "partition", "person", "person_bg", "bilateral_person", "target", "target_read", "target_person_read", "bone_person"):
            raise ValueError("Graph self_attention_scope must be neighbors, partition, person, person_bg, bilateral_person, target, target_read, target_person_read or bone_person.")
        binding["self_attention_scope"] = self_scope
        isolate = source.get("isolate_self_attention", False)
        if type(isolate) is not bool:
            raise ValueError("Graph isolate_self_attention must be a boolean.")
        binding["isolate_self_attention"] = isolate
        person_background = source.get("person_read_background", True)
        if type(person_background) is not bool:
            raise ValueError("Graph person_read_background must be a boolean.")
        binding["person_read_background"] = person_background
        threshold = source.get("isolation_min_weight", 0.0)
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Graph isolation_min_weight must be between 0 and 1.")
        binding["isolation_min_weight"] = threshold
        overlap_mode = source.get("overlap_mode", "blend")
        if overlap_mode not in ("blend", "nearest"):
            raise ValueError("Graph overlap_mode must be blend or nearest.")
        binding["overlap_mode"] = overlap_mode
        if route_samples > 1 and overlap_mode != "nearest":
            raise ValueError("Graph route_samples greater than 1 requires nearest overlap mode.")
        token_bias = source.get("token_bias", 0.0)
        bias_indices = source.get("token_bias_indices", [])
        if not isinstance(token_bias, (int, float)) or not math.isfinite(token_bias):
            raise ValueError("Graph token_bias must be finite.")
        if (not isinstance(bias_indices, list)
                or any(type(index) is not int or index < 0 for index in bias_indices)
                or len(set(bias_indices)) != len(bias_indices)):
            raise ValueError("Graph token_bias_indices must contain unique nonnegative integers.")
        if token_bias != 0 and not bias_indices:
            raise ValueError("Graph token_bias requires token_bias_indices.")
        if bias_indices:
            binding["token_bias"], binding["token_bias_indices"] = token_bias, bias_indices.copy()
        if "reference_binding" in source:
            reference = source["reference_binding"]
            if (not isinstance(reference, list) or len(reference) != 2
                    or type(reference[0]) is not int or not isinstance(reference[1], str)
                    or tuple(reference) not in identities):
                raise ValueError("Graph reference_binding must identify an existing [person, bone].")
            delta_scale = source.get("delta_scale", 0.5)
            if not isinstance(delta_scale, (int, float)) or not math.isfinite(delta_scale) or delta_scale < 0:
                raise ValueError("Graph delta_scale must be finite and nonnegative.")
            binding["reference_binding"], binding["delta_scale"] = tuple(reference), delta_scale
            gain_limit = source.get("delta_gain_limit", 4.0)
            if not isinstance(gain_limit, (int, float)) or not math.isfinite(gain_limit) or gain_limit <= 0:
                raise ValueError("Graph delta_gain_limit must be finite and greater than 0.")
            binding["delta_gain_limit"] = gain_limit
            reference_attention = source.get("reference_attention", "independent")
            if reference_attention not in ("independent", "target"):
                raise ValueError("Graph reference_attention must be independent or target.")
            binding["reference_attention"] = reference_attention
            direct_mix = source.get("reference_direct_mix", 0.0)
            if (not isinstance(direct_mix, (int, float)) or not math.isfinite(direct_mix)
                    or not 0 <= direct_mix <= 1):
                raise ValueError("Graph reference_direct_mix must be between 0 and 1.")
            binding["reference_direct_mix"] = direct_mix
            if "reference_direct_mix_end" in source:
                mix_end = source["reference_direct_mix_end"]
                if (not isinstance(mix_end, (int, float)) or not math.isfinite(mix_end)
                        or not 0 <= mix_end <= 1):
                    raise ValueError("Graph reference_direct_mix_end must be between 0 and 1.")
                if "cross_start_percent" not in source or "cross_end_percent" not in source:
                    raise ValueError("Graph reference_direct_mix_end requires a cross-attention time window.")
                binding["reference_direct_mix_end"] = mix_end
            if "reference_delta_tokens" in source:
                selected = source["reference_delta_tokens"]
                if (reference_attention != "target" or not isinstance(selected, list) or not selected
                        or any(type(index) is not int or index < 0 for index in selected)
                        or len(set(selected)) != len(selected)):
                    raise ValueError("Graph reference_delta_tokens requires target reference and unique nonnegative indices.")
                binding["reference_delta_tokens"] = selected.copy()
            if "reference_baseline_tokens" in source:
                baseline_tokens = source["reference_baseline_tokens"]
                if (reference_attention != "target" or not isinstance(baseline_tokens, list) or not baseline_tokens
                        or any(type(index) is not int or index < 0 for index in baseline_tokens)
                        or len(set(baseline_tokens)) != len(baseline_tokens)):
                    raise ValueError("Graph reference_baseline_tokens requires target reference and unique nonnegative indices.")
                binding["reference_baseline_tokens"] = baseline_tokens.copy()
        elif "delta_scale" in source and not (null_contrast or auto_contrast or self_contrast or causal_contrast):
            raise ValueError("Graph delta_scale requires reference_binding.")
        elif "reference_attention" in source:
            raise ValueError("Graph reference_attention requires reference_binding.")
        elif "reference_delta_tokens" in source:
            raise ValueError("Graph reference_delta_tokens requires reference_binding.")
        elif "delta_gain_limit" in source and not (null_contrast or auto_contrast or self_contrast or causal_contrast):
            raise ValueError("Graph delta_gain_limit requires reference_binding.")
        elif "reference_baseline_tokens" in source:
            raise ValueError("Graph reference_baseline_tokens requires reference_binding.")
        elif "reference_direct_mix" in source:
            raise ValueError("Graph reference_direct_mix requires reference_binding.")
        elif "reference_direct_mix_end" in source:
            raise ValueError("Graph reference_direct_mix_end requires reference_binding.")
        if "reference_delta_normalization" in source:
            normalization = source["reference_delta_normalization"]
            if normalization not in ("all", "selected"):
                raise ValueError("Graph reference_delta_normalization must be all or selected.")
            if normalization == "selected" and "reference_delta_tokens" not in binding:
                raise ValueError("Graph selected reference_delta_normalization requires reference_delta_tokens.")
            binding["reference_delta_normalization"] = normalization
        binding["joints"] = BONES[binding["bone"]]
        profiles.append((binding.get("start_percent", 0), binding.get("end_percent", 1),
                         binding.get("min_grid_size", 0),
                         tuple(sorted(set(binding.get("block_types", ("input", "middle", "output"))))),
                         self_strength, self_scope, overlap_mode, route_samples))
    if len(set(profiles)) != 1:
        raise ValueError("Graph bindings must share their time window, minimum grid, block_types, self_attention_strength, self_attention_scope, overlap_mode and route_samples.")
    return bindings


def attach_person_geometry(bindings, pose, confidence_threshold, include_unbound=False):
    width, height = pose["canvas_width"], pose["canvas_height"]
    people = {}
    for binding in bindings:
        person = binding["person"]
        if person not in people:
            flat = pose["people"][person]["pose_keypoints_2d"]
            visible = {joint: (flat[joint * 3] / width, flat[joint * 3 + 1] / height)
                       for joint in range(18) if flat[joint * 3 + 2] > 0
                       and flat[joint * 3 + 2] >= confidence_threshold}
            extend_distal = any(b.get("normalize_route_weights") for b in bindings)

            def _seg_with_distal(bname, a_idx, b_idx):
                ax, ay = visible[a_idx]
                bx, by = visible[b_idx]
                if extend_distal and bname in DISTAL_BONES:
                    bx = max(0.0, min(1.0, bx + 0.35 * (bx - ax)))
                    by = max(0.0, min(1.0, by + 0.35 * (by - ay)))
                return (ax, ay, bx, by)

            ext_segs = tuple(_seg_with_distal(bname, a, b) for bname, (a, b) in BONES.items() if a in visible and b in visible)
            if 8 in visible and 11 in visible:
                ext_segs = ext_segs + ((*visible[8], *visible[11]),)
            all_x = [p[0] for p in visible.values()] + [s[2] for s in ext_segs]
            all_y = [p[1] for p in visible.values()] + [s[3] for s in ext_segs]
            people[person] = {
                "person_bounds": (min(all_x), min(all_y), max(all_x), max(all_y)),
                "person_segments": ext_segs,
                "person_torso": tuple(visible[joint] for joint in (2, 5, 11, 8))
                                if all(joint in visible for joint in (2, 5, 11, 8)) else (),
                "person_chains": {
                    chain: tuple(_seg_with_distal(b, BONES[b][0], BONES[b][1])
                                 for b in bones if BONES[b][0] in visible and BONES[b][1] in visible)
                    for chain, bones in LIMB_CHAINS.items()
                },
                "person_head_segments": tuple(
                    (*visible[BONES[b][0]], *visible[BONES[b][1]])
                    for b in HEAD_BONES if BONES[b][0] in visible and BONES[b][1] in visible
                ),
                "person_visible": visible,
            }
        binding.update({k: v for k, v in people[person].items() if k != "person_visible"})
        bone_name = binding.get("bone", "")
        opposite_name = ("left_" + bone_name[len("right_"):] if bone_name.startswith("right_")
                         else "right_" + bone_name[len("left_"):] if bone_name.startswith("left_") else None)
        if opposite_name and opposite_name in BONES:
            oa, ob = BONES[opposite_name]
            vis = people[person]["person_visible"]
            if oa in vis and ob in vis:
                binding["opposite_segment"] = (*vis[oa], *vis[ob])
        chain_name = BONE_TO_CHAIN.get(bone_name)
        if chain_name:
            own_segs = people[person]["person_chains"].get(chain_name, ())
            if own_segs:
                binding["own_chain_segments"] = own_segs
            opp_chain = OPPOSITE_CHAIN[chain_name]
            opp_segs = people[person]["person_chains"].get(opp_chain, ())
            if opp_segs:
                binding["opposite_chain_segments"] = opp_segs
    if include_unbound:
        obstacles = []
        for person, item in enumerate(pose["people"]):
            if person in people:
                continue
            flat = item.get("pose_keypoints_2d", [])
            if len(flat) != 54 or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in flat):
                continue
            visible = {joint: (flat[joint * 3] / width, flat[joint * 3 + 1] / height)
                       for joint in range(18) if flat[joint * 3 + 2] > 0
                       and flat[joint * 3 + 2] >= confidence_threshold}
            edges = [(a, b) for a, b in (*BONES.values(), (8, 11)) if a in visible and b in visible]
            connected = {joint for edge in edges for joint in edge}
            segments = (tuple((*visible[a], *visible[b]) for a, b in edges)
                        + tuple((*visible[joint], *visible[joint]) for joint in visible if joint not in connected))
            if not segments:
                continue
            obstacles.append({"person": person,
                              "person_bounds": (min(point[0] for point in visible.values()),
                                                min(point[1] for point in visible.values()),
                                                max(point[0] for point in visible.values()),
                                                max(point[1] for point in visible.values())),
                              "person_segments": segments,
                              "person_torso": tuple(visible[joint] for joint in (2, 5, 11, 8))
                              if all(joint in visible for joint in (2, 5, 11, 8)) else ()})
        for binding in bindings:
            binding["unbound_person_geometry"] = tuple(obstacles)


def _inside_polygon(px, py, polygon):
    inside = False
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        if (ay > py) != (by > py) and px < ax + (py - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def build_person_regions(bindings, height, width):
    people = {}
    for binding in bindings:
        person = binding["person"]
        if person not in people:
            people[person] = {"bounds": binding["person_bounds"], "radius": binding["radius"],
                              "segments": binding["person_segments"], "torso": binding["person_torso"]}
        people[person]["radius"] = max(people[person]["radius"], binding["radius"])
    radius = max(binding["radius"] for binding in bindings)
    for person in bindings[0].get("unbound_person_geometry", ()):
        people[person["person"]] = {"bounds": person["person_bounds"], "radius": radius,
                                    "segments": person["person_segments"], "torso": person["person_torso"]}
    groups = {person: [] for person in sorted(people)}
    background = []
    for y in range(height):
        py = (y + 0.5) / height
        for x in range(width):
            px = (x + 0.5) / width
            candidates = []
            for person, data in people.items():
                x0, y0, x1, y1 = data["bounds"]
                radius = data["radius"]
                if x0 - radius <= px <= x1 + radius and y0 - radius <= py <= y1 + radius:
                    distance = min(_segment_projection(px, py, *segment)[0] for segment in data["segments"])
                    if distance <= radius or _inside_polygon(px, py, data["torso"]):
                        candidates.append((distance, person))
            index = y * width + x
            if not candidates:
                background.append(index)
                continue
            owner = min(candidates)[1]
            groups[owner].append(index)
    return list(groups.values()) + [background]


def _focus_factor(binding, position, px, py, ax, ay, bx, by, radius):
    offset = (position - binding["focus_position"]) / binding["focus_sigma"]
    weight = min(1.0, binding.get("focus_gain", 1.0) * math.exp(-0.5 * offset * offset))
    if "focus_side" in binding:
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        signed = ((dx / length) * (py - ay) - (dy / length) * (px - ax)) / radius if length else 0.0
        offset = (signed - binding["focus_side"]) / binding["focus_side_sigma"]
        weight *= math.exp(-0.5 * offset * offset)
    return weight


def build_routes(bindings, height, width):
    spatial = []
    owners = {}
    focused_ownership = any("focus_sigma" in binding for binding in bindings)
    for binding_index, binding in enumerate(bindings):
        ax, ay = binding["points"][0]
        bx, by = binding["points"][-1]
        if binding.get("normalize_route_weights") and binding.get("bone") in DISTAL_BONES:
            # COCO-18은 손목/발목에서 끝나므로 말단 사지 선분을 손·건틀릿 또는 발·부츠까지 35% 연장한다.
            ext_x = bx + 0.35 * (bx - ax)
            ext_y = by + 0.35 * (by - ay)
            bx = max(0.0, min(1.0, ext_x))
            by = max(0.0, min(1.0, ext_y))
        dx, dy = binding.get("route_offset", (0.0, 0.0))
        if "route_offset_local" in binding:
            along, side = binding["route_offset_local"]
            length = math.hypot(bx - ax, by - ay)
            if length == 0:
                raise ValueError("Graph route_offset_local requires a nonzero bone length.")
            ux, uy = (bx - ax) / length, (by - ay) / length
            dx = binding["radius"] * (along * ux - side * uy)
            dy = binding["radius"] * (along * uy + side * ux)
        ax, ay, bx, by = ax + dx, ay + dy, bx + dx, by + dy
        samples = binding.get("route_samples", 1)
        if samples > 1:
            radius = binding["radius"]
            x0, x1 = max(0, math.floor((min(ax, bx) - radius) * width)), min(width, math.ceil((max(ax, bx) + radius) * width))
            y0, y1 = max(0, math.floor((min(ay, by) - radius) * height)), min(height, math.ceil((max(ay, by) + radius) * height))
            indices, weights = [], []
            for y in range(y0, y1):
                for x in range(x0, x1):
                    weight = 0.0
                    ownership_weight = 0.0
                    distance_sum = 0.0
                    for sy in range(samples):
                        for sx in range(samples):
                            px = (x + (sx + 0.5) / samples) / width
                            py = (y + (sy + 0.5) / samples) / height
                            distance, position = _segment_projection(px, py, ax, ay, bx, by)
                            distance_sum += distance
                            if distance > radius:
                                continue
                            taper = binding.get("joint_falloff", 0.0)
                            factor = max(0.0, min(1.0, position / taper, (1.0 - position) / taper)) if taper else 1.0
                            coverage = factor * math.exp(-0.5 * (distance / radius) ** 2)
                            ownership_weight += coverage
                            if "focus_sigma" in binding:
                                coverage *= _focus_factor(binding, position, px, py, ax, ay, bx, by, radius)
                            weight += coverage
                    weight /= samples * samples
                    ownership_weight /= samples * samples
                    if (ownership_weight if focused_ownership else weight) == 0:
                        continue
                    index = y * width + x
                    indices.append(index)
                    weights.append(weight)
                    rank = (distance_sum / (samples * samples), binding["person"], binding["bone"])
                    if index not in owners or rank < owners[index][0]:
                        owners[index] = (rank, binding_index)
            spatial.append((tuple(indices), tuple(weights)))
            continue
        radius = binding["radius"] + 0.5 / min(height, width)
        x0, x1 = max(0, math.floor((min(ax, bx) - radius) * width)), min(width, math.ceil((max(ax, bx) + radius) * width))
        y0, y1 = max(0, math.floor((min(ay, by) - radius) * height)), min(height, math.ceil((max(ay, by) + radius) * height))
        indices, weights = [], []
        for y in range(y0, y1):
            for x in range(x0, x1):
                distance, position = _segment_projection((x + 0.5) / width, (y + 0.5) / height, ax, ay, bx, by)
                if distance > radius:
                    continue
                index = y * width + x
                indices.append(index)
                weight = math.exp(-0.5 * (distance / radius) ** 2)
                falloff = binding.get("joint_falloff", 0.0)
                if falloff:
                    weight *= max(0.0, min(1.0, position / falloff, (1.0 - position) / falloff))
                if "focus_sigma" in binding:
                    weight *= _focus_factor(binding, position, (x + 0.5) / width, (y + 0.5) / height,
                                            ax, ay, bx, by, binding["radius"])
                weights.append(weight)
                rank = (distance, binding["person"], binding["bone"])
                if index not in owners or rank < owners[index][0]:
                    owners[index] = (rank, binding_index)
        spatial.append((tuple(indices), tuple(weights)))
    for binding_index, (indices, weights) in enumerate(spatial):
        if bindings[binding_index].get("overlap_mode", "blend") == "nearest":
            selected = [(index, weight) for index, weight in zip(indices, weights)
                        if owners[index][1] == binding_index]
        else:
            selected = [(index, weight) for index, weight in zip(indices, weights)
                        if bindings[owners[index][1]]["person"] == bindings[binding_index]["person"]]
        minimum = bindings[binding_index].get("route_min_weight", 0.0)
        sel_indices = tuple(index for index, _ in selected)
        sel_weights = [weight for _, weight in selected]
        if bindings[binding_index].get("normalize_route_weights") and sel_weights:
            peak = max(sel_weights)
            if peak > 0:
                sel_weights = [weight / peak for weight in sel_weights]
        spatial[binding_index] = (sel_indices,
                                  tuple(max(weight, minimum) if weight > 0 else 0 for weight in sel_weights))
    owned = [[] for _ in bindings]
    for index, (_, owner) in sorted(owners.items()):
        owned[owner].append(index)
    background = tuple(index for index in range(height * width) if index not in owners)
    allowed = []
    for binding in bindings:
        neighbors = [j for j, other in enumerate(bindings)
                     if binding["person"] == other["person"]
                     and set(binding["joints"]).intersection(other["joints"])]
        allowed.append(tuple(sorted(set(background).union(*(owned[j] for j in neighbors)))))
    halo = None
    if any(binding.get("track_latent_limb") for binding in bindings):
        halo = []
        halo_owners = {}
        raw_halos = []
        for binding_index, binding in enumerate(bindings):
            ax, ay = binding["points"][0]
            bx, by = binding["points"][-1]
            dx, dy = binding.get("route_offset", (0.0, 0.0))
            if "route_offset_local" in binding:
                along, side = binding["route_offset_local"]
                length = math.hypot(bx - ax, by - ay)
                ux, uy = (bx - ax) / length, (by - ay) / length
                dx = binding["radius"] * (along * ux - side * uy)
                dy = binding["radius"] * (along * uy + side * ux)
            ax, ay, bx, by = ax + dx, ay + dy, bx + dx, by + dy
            halo_r = binding["radius"] + 0.045
            x0, x1 = max(0, math.floor((min(ax, bx) - halo_r) * width)), min(width, math.ceil((max(ax, bx) + halo_r) * width))
            y0, y1 = max(0, math.floor((min(ay, by) - halo_r) * height)), min(height, math.ceil((max(ay, by) + halo_r) * height))
            cells = []
            for y in range(y0, y1):
                py = (y + 0.5) / height
                for x in range(x0, x1):
                    px = (x + 0.5) / width
                    index = y * width + x
                    if index in owners:
                        continue
                    dist, _ = _segment_projection(px, py, ax, ay, bx, by)
                    if dist <= halo_r:
                        w_geo = math.exp(-0.5 * (dist / halo_r) ** 2)
                        cells.append((index, w_geo))
                        rank = (dist, binding["person"], binding["bone"])
                        if index not in halo_owners or rank < halo_owners[index][0]:
                            halo_owners[index] = (rank, binding_index)
            raw_halos.append(cells)
        for binding_index, cells in enumerate(raw_halos):
            selected_h = [(idx, w) for idx, w in cells if halo_owners[idx][1] == binding_index]
            halo.append((tuple(idx for idx, _ in selected_h), tuple(w for _, w in selected_h)))
    result = {"spatial": spatial, "owned": owned, "background": background, "allowed": allowed}
    if halo is not None:
        result["halo"] = halo
    return result


def _active_bindings(q, options):
    height, width = options["activations_shape"][-2:]
    if height * width != q.shape[1]:
        raise ValueError("Graph bone routing requires full-frame 2D spatial attention.")
    bindings = options["bone_prompt"]["bindings"]
    first = bindings[0]
    if min(height, width) < first.get("min_grid_size", 0):
        return [], height, width
    if "block_types" in first and options["block"][0] not in first["block_types"]:
        return [], height, width
    return [binding for binding in bindings if binding["strength"] > 0], height, width


def _segment_cells(segment, radius, height, width):
    ax, ay, bx, by = segment
    eff_r = radius + 0.5 / min(height, width)
    x0, x1 = max(0, math.floor((min(ax, bx) - eff_r) * width)), min(width, math.ceil((max(ax, bx) + eff_r) * width))
    y0, y1 = max(0, math.floor((min(ay, by) - eff_r) * height)), min(height, math.ceil((max(ay, by) + eff_r) * height))
    cells = set()
    for y in range(y0, y1):
        py = (y + 0.5) / height
        for x in range(x0, x1):
            px = (x + 0.5) / width
            if _segment_projection(px, py, ax, ay, bx, by)[0] <= eff_r:
                cells.add(y * width + x)
    return cells


def _routes(layout, bindings, height, width):
    # 이 캐시는 APPLY_MODEL에서 생성되고 해당 U-Net 호출이 끝나면 폐기된다.
    cache = layout["route_cache"]
    if (height, width) not in cache:
        cache[height, width] = build_routes(bindings, height, width)
        scope = bindings[0].get("self_attention_scope")
        needs_persons = scope in ("person", "person_bg", "bilateral_person", "target_person_read", "bone_person") or any(
            binding.get("track_latent_limb") or binding.get("anti_bleed") for binding in bindings)
        if needs_persons and "person_bounds" in bindings[0]:
            cache[height, width]["person_groups"] = build_person_regions(bindings, height, width)
            cache[height, width]["person_ids"] = sorted(
                {binding["person"] for binding in bindings}
                | {person["person"] for person in bindings[0].get("unbound_person_geometry", ())})
        if scope == "bone_person" or any(binding.get("anti_bleed") for binding in bindings):
            cache[height, width]["opposite_cells"] = [
                _segment_cells(binding["opposite_segment"], binding["radius"], height, width)
                if "opposite_segment" in binding else set()
                for binding in bindings
            ]
            opp_chains = []
            own_chains = []
            for binding in bindings:
                c_cells = set()
                for seg in binding.get("opposite_chain_segments", ()):
                    c_cells |= _segment_cells(seg, max(binding["radius"], 0.025), height, width)
                opp_chains.append(c_cells)
                o_cells = set()
                for seg in binding.get("own_chain_segments", ()):
                    o_cells |= _segment_cells(seg, max(binding["radius"], 0.025), height, width)
                own_chains.append(o_cells)
            cache[height, width]["opposite_chain_cells"] = opp_chains
            cache[height, width]["own_chain_cells"] = own_chains
        if scope in ("bilateral_person", "bone_person") or any(binding.get("anti_bleed") for binding in bindings):
            if "person_chains" in bindings[0]:
                chain_map = {}
                head_map = {}
                for binding in bindings:
                    pid = binding["person"]
                    if pid not in chain_map and "person_chains" in binding:
                        r_chain = max(b["radius"] for b in bindings if b["person"] == pid)
                        r_limb = min(r_chain, 0.032)
                        p_chains = {}
                        for cname, segs in binding["person_chains"].items():
                            cells = set()
                            for seg in segs:
                                cells |= _segment_cells(seg, r_limb, height, width)
                            p_chains[cname] = cells
                        chain_map[pid] = p_chains
                        h_cells = set()
                        for seg in binding.get("person_head_segments", ()):
                            h_cells |= _segment_cells(seg, max(r_limb, 0.04), height, width)
                        head_map[pid] = h_cells
                cache[height, width]["person_chain_cells"] = chain_map
                cache[height, width]["person_head_cells"] = head_map
    return cache[height, width]


def _rms(values):
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    return values.square().mean(-1, keepdim=True).sqrt()


def _track_spatial_routes(bindings, routes, layout, height, width):
    """실시간 셀프 어텐션 키 유사도를 사용해 본별 공간 인덱스와 가중치를 보정한다."""
    live = layout.get("live_features", {}).get((height, width))
    if live is None or "halo" not in routes or "person_groups" not in routes:
        return routes["spatial"]
    people = routes["person_ids"]
    person_regions = dict(zip(people, routes["person_groups"][:-1]))
    bg_cells = routes["person_groups"][-1]
    if not bg_cells:
        return routes["spatial"]
    # 정규화된 배경 프로토타입 (B, D)
    bg_proto = live[:, bg_cells].mean(dim=1)
    bg_proto = bg_proto / bg_proto.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    person_protos = {}
    for pid, p_cells in person_regions.items():
        if p_cells:
            pp = live[:, p_cells].mean(dim=1)
            person_protos[pid] = pp / pp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    refined = []
    for binding, (core_idx, core_w), (halo_idx, halo_w) in zip(bindings, routes["spatial"], routes["halo"]):
        if not binding.get("track_latent_limb") or binding["person"] not in person_protos or (not core_idx and not halo_idx):
            refined.append((core_idx, core_w))
            continue
        p_proto = person_protos[binding["person"]]
        all_idx = list(core_idx) + list(halo_idx)
        feats = live[:, all_idx]  # (B, M, D)
        fg_sim = (feats * p_proto.unsqueeze(1)).sum(dim=-1)  # (B, M)
        bg_sim = (feats * bg_proto.unsqueeze(1)).sum(dim=-1)
        margin = (fg_sim - bg_sim).mean(dim=0).tolist()  # (M,)
        n_core = len(core_idx)
        new_idx, new_w = [], []
        for i in range(n_core):
            fg_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 8.0 * margin[i]))))
            w = core_w[i] * (0.35 + 0.65 * fg_prob)
            if w > 1e-4:
                new_idx.append(core_idx[i])
                new_w.append(w)
        for j in range(len(halo_idx)):
            m_val = margin[n_core + j]
            if m_val > 0.03:
                fg_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 10.0 * (m_val - 0.06)))))
                w = halo_w[j] * fg_prob
                if w > 0.08:
                    new_idx.append(halo_idx[j])
                    new_w.append(w)
        if binding.get("normalize_route_weights") and new_w:
            peak = max(new_w)
            if peak > 0:
                new_w = [w / peak for w in new_w]
        refined.append((tuple(new_idx), tuple(new_w)))
    return refined


def graph_cross_attention(q, k, v, options, attention):
    call_options = {"attn_precision": options.get("attn_precision"), "transformer_options": options}
    heads = options["n_heads"]
    layout = options["bone_prompt"]
    base_tokens = layout["base_tokens"]
    if k.shape[1] != base_tokens + layout["bone_tokens"]:
        raise ValueError("Graph bone context length changed; check other attention patches.")
    base = attention(q, k[:, :base_tokens], v[:, :base_tokens], heads, **call_options)
    bindings, height, width = _active_bindings(q, options)
    if not bindings:
        return base
    routes = _routes(layout, bindings, height, width)
    spatial_routes = (_track_spatial_routes(bindings, routes, layout, height, width)
                      if any(binding.get("track_latent_limb") for binding in bindings) else routes["spatial"])
    # anti-bleed 억제 영역 사전 계산 (디코더 전용 반대쪽 사지 체인 + 동일 인물의 중립 몸체)
    repel_regions = None
    is_decoder = options["block"][0] == "output"
    if (any(binding.get("anti_bleed") for binding in bindings)
            and "person_groups" in routes
            and (is_decoder or not bindings[0].get("decoder_focus"))):
        people = routes["person_ids"]
        person_regions = dict(zip(people, routes["person_groups"][:-1]))
        all_bound = {idx for owned in routes["owned"] for idx in owned}
        repel_regions = []
        opp_chain_list = routes.get("opposite_chain_cells")
        own_chain_list = routes.get("own_chain_cells")
        for b_idx, (binding, (indices, _)) in enumerate(zip(bindings, spatial_routes)):
            has_contrast = ("reference_start" in binding and binding["reference_start"] != binding["start"]) or binding.get("self_contrast")
            if not binding.get("anti_bleed") or not has_contrast or not indices:
                repel_regions.append(((), ()))
                continue
            own_set = set(indices)
            own_chain = own_chain_list[b_idx] if own_chain_list else set()
            if binding.get("causal_contrast"):
                # 해부학적으로 정확히 대응되는 반대쪽 본에만 앵커링 (예: "gauntlet"이 다리에 주입되지 않도록 제한).
                opp_cells = routes["opposite_cells"][b_idx] - all_bound - own_set - own_chain
            else:
                raw_opp = opp_chain_list[b_idx] if (opp_chain_list and opp_chain_list[b_idx]) else routes["opposite_cells"][b_idx]
                opp_cells = raw_opp - all_bound - own_set - own_chain
            p_cells = set(person_regions.get(binding["person"], ()))
            neutral_cells = p_cells - all_bound - own_set - own_chain - opp_cells
            repel_regions.append((tuple(sorted(opp_cells)), tuple(sorted(neutral_cells))))

    context_queries = {}
    requests = []
    repel_requests = []
    for b_idx, (binding, (indices, _)) in enumerate(zip(bindings, spatial_routes)):
        auto_biases = tuple(binding.get("auto_token_biases", ()))
        if binding.get("self_contrast"):
            novel = tuple(binding.get("self_contrast_indices", ()))
            pos_biases = tuple(binding.get("self_contrast_pos_biases", ()))
            if novel:
                specs = [
                    (binding["start"], binding["end"], 0, (), None, (), False, (), pos_biases),
                    (binding["start"], binding["end"], -1e4, novel, None, (), False, (), ()),
                ]
            else:
                specs = []
        else:
            specs = [(binding["start"], binding["end"], binding.get("token_bias", 0),
                      tuple(binding.get("token_bias_indices", ())),
                      (binding["reference_start"], binding["reference_end"])
                      if binding.get("reference_attention") == "target" else None,
                      tuple(binding.get("reference_delta_tokens", ())),
                      binding.get("reference_delta_normalization") == "selected",
                      tuple(binding.get("reference_baseline_tokens", ())),
                      auto_biases)]
            if "reference_start" in binding and binding.get("reference_attention") != "target":
                specs.append((binding["reference_start"], binding["reference_end"],
                              binding["reference_token_bias"], tuple(binding["reference_token_bias_indices"]), None, (), False, (), ()))
            elif (binding.get("reference_attention") == "target"
                  and (binding.get("reference_direct_mix", 0.0) or binding.get("reference_direct_mix_end", 0.0))):
                specs.append((binding["start"], binding["end"], binding.get("token_bias", 0),
                              tuple(binding.get("token_bias_indices", ())), None, (), False, (), ()))
        jobs = []
        for start, end, bias, biased, reference, delta_tokens, selected_only, baseline_tokens, token_biases in specs:
            key = (start, end, bias, tuple(sorted(biased)) if bias else (), reference, tuple(sorted(delta_tokens)),
                   selected_only, tuple(sorted(baseline_tokens)), token_biases)
            queries = context_queries.setdefault(key, [])
            jobs.append((key, len(queries)))
            queries.extend(indices)
        requests.append(jobs)
        r_jobs = []
        if repel_regions is not None:
            opp_idx, neu_idx = repel_regions[b_idx]
            if binding.get("causal_contrast"):
                # 반대쪽 대응 본에만 중립 참조 앵커링 적용 (specs[1] = 깨끗한 공유 참조 사용, 보색 변질 없음).
                if opp_idx and len(specs) >= 2:
                    start, end, bias, biased, reference, delta_tokens, selected_only, baseline_tokens, token_biases = specs[1]
                    key = (start, end, bias, tuple(sorted(biased)) if bias else (), reference, tuple(sorted(delta_tokens)),
                           selected_only, tuple(sorted(baseline_tokens)), token_biases)
                    queries = context_queries.setdefault(key, [])
                    r_jobs.append((key, len(queries)))
                    queries.extend(opp_idx)
            else:
                combined_repel = list(opp_idx) + list(neu_idx)
                if combined_repel and len(specs) >= 2:
                    for start, end, bias, biased, reference, delta_tokens, selected_only, baseline_tokens, token_biases in specs[:2]:
                        key = (start, end, bias, tuple(sorted(biased)) if bias else (), reference, tuple(sorted(delta_tokens)),
                               selected_only, tuple(sorted(baseline_tokens)), token_biases)
                        queries = context_queries.setdefault(key, [])
                        r_jobs.append((key, len(queries)))
                        queries.extend(combined_repel)
        repel_requests.append(r_jobs)
    context_outputs = {}
    for key, indices in context_queries.items():
        if not indices:
            continue
        start, end, bias, biased, reference, delta_tokens, selected_only, baseline_tokens, token_biases = key
        keys = k[:, base_tokens + start:base_tokens + end]
        values = v[:, base_tokens + start:base_tokens + end]
        if reference is not None:
            reference_values = v[:, base_tokens + reference[0]:base_tokens + reference[1]]
            if baseline_tokens:
                reference_values = reference_values[:, list(baseline_tokens)].mean(dim=1, keepdim=True)
            values = values - reference_values
            if selected_only:
                keys, values = keys[:, list(delta_tokens)], values[:, list(delta_tokens)]
            elif delta_tokens:
                token_mask = values.new_zeros((1, values.shape[1], 1))
                token_mask[:, list(delta_tokens)] = 1
                values = values * token_mask
        mask = None
        if token_biases:
            mask = q.new_tensor(token_biases).reshape(1, 1, -1)
        if bias != 0:
            if mask is None:
                mask = q.new_zeros((1, 1, keys.shape[1]))
            positions = [i for i, token in enumerate(delta_tokens) if token in biased] if selected_only else list(biased)
            mask[:, :, positions] = mask[:, :, positions] + bias
        context_outputs[key] = attention(q[:, indices], keys, values, heads, mask=mask, **call_options)
    change = base.new_zeros(base.shape)
    overlap = base.new_zeros((base.shape[0], base.shape[1], 1))
    for binding, (indices, weights), jobs in zip(bindings, spatial_routes, requests):
        if not indices or not jobs:
            continue
        indices = list(indices)
        key, offset = jobs[0]
        local = context_outputs[key][:, offset:offset + len(indices)]
        direct = local
        if binding.get("self_contrast"):
            neg_key, neg_offset = jobs[1]
            delta = local - context_outputs[neg_key][:, neg_offset:neg_offset + len(indices)]
            base_i = base[:, indices]
            delta_rms = _rms(delta)
            limit = binding["delta_scale"] * _rms(base_i)
            scale = (limit / delta_rms.clamp_min(1e-6)).clamp_max(binding.get("delta_gain_limit", 4.0))
            local = base_i + scale * delta
        elif binding.get("auto_contrast"):
            base_i = base[:, indices]
            base_f = base_i.float()
            local_f = local.float()
            proj = (local_f * base_f).sum(dim=-1, keepdim=True) / base_f.square().sum(dim=-1, keepdim=True).clamp_min(1e-6)
            delta = (local_f - proj * base_f).to(base.dtype)
            delta_rms = _rms(delta)
            novelty_factor = binding.get("auto_novelty_factor", 1.0)
            limit = binding["delta_scale"] * novelty_factor * _rms(base_i)
            scale = (limit / delta_rms.clamp_min(1e-6)).clamp_max(binding.get("delta_gain_limit", 4.0))
            local = base_i + scale * delta
        elif binding.get("reference_attention") == "target":
            delta = local
            if binding.get("reference_direct_mix", 0.0) or binding.get("reference_direct_mix_end", 0.0):
                key, offset = jobs[1]
                direct = context_outputs[key][:, offset:offset + len(indices)]
        elif "reference_start" in binding:
            key, offset = jobs[1]
            delta = local - context_outputs[key][:, offset:offset + len(indices)]
        if not binding.get("auto_contrast") and not binding.get("self_contrast") and "reference_start" in binding:
            base_i = base[:, indices]
            delta_rms = _rms(delta)
            limit = binding["delta_scale"] * _rms(base_i)
            scale = (limit / delta_rms.clamp_min(1e-6)).clamp_max(binding.get("delta_gain_limit", 4.0))
            local = base_i + scale * delta
            mix = binding.get("reference_direct_mix_value", binding.get("reference_direct_mix", 0.0))
            if binding.get("reference_direct_mix", 0.0) or binding.get("reference_direct_mix_end", 0.0):
                local = (1 - mix) * local + mix * direct
        block_scale = 0.35 if (binding.get("decoder_focus") and options["block"][0] != "output") else 1.0
        coverage = (base.new_tensor(weights).reshape(1, -1, 1)
                    * binding.get("gate", 1.0) * binding.get("cross_gate", 1.0)
                    * binding.get("pose_lock_gate", 1.0) * block_scale)
        change[:, indices] += coverage * binding["strength"] * (local - base[:, indices])
        overlap[:, indices] += coverage
    if repel_regions is not None:
        repel_change = base.new_zeros(base.shape)
        repel_count = base.new_zeros((base.shape[0], base.shape[1], 1))
        for binding, (opp_idx, neu_idx), r_jobs in zip(bindings, repel_regions, repel_requests):
            if not r_jobs:
                continue
            block_scale = 0.35 if (binding.get("decoder_focus") and options["block"][0] != "output") else 1.0
            if binding.get("causal_contrast"):
                # 반대쪽 대응 본을 causal-clean 중립 공유 참조 방향으로 부드럽게 당긴다(보색 변질 방지).
                opp_list = list(opp_idx)
                n_opp = len(opp_list)
                ref_k, ref_off = r_jobs[0]
                ref_out = context_outputs[ref_k][:, ref_off:ref_off + n_opp]
                r_cov = (0.35 * binding.get("gate", 1.0) * binding.get("cross_gate", 1.0)
                         * binding.get("pose_lock_gate", 1.0) * block_scale)
                repel_change[:, opp_list] += r_cov * binding["strength"] * (ref_out - base[:, opp_list])
                repel_count[:, opp_list] += 1.0
                continue
            combined = list(opp_idx) + list(neu_idx)
            n_total = len(combined)
            pos_k, pos_off = r_jobs[0]
            neg_k, neg_off = r_jobs[1]
            r_delta = (context_outputs[pos_k][:, pos_off:pos_off + n_total]
                       - context_outputs[neg_k][:, neg_off:neg_off + n_total])
            r_base = base[:, combined]
            r_rms = _rms(r_delta)
            r_limit = binding["delta_scale"] * _rms(r_base)
            r_scale = (r_limit / r_rms.clamp_min(1e-6)).clamp_max(binding.get("delta_gain_limit", 4.0))
            r_weights = [0.55] * len(opp_idx) + [0.12] * len(neu_idx)
            r_cov = (base.new_tensor(r_weights).reshape(1, -1, 1)
                     * binding.get("gate", 1.0) * binding.get("cross_gate", 1.0)
                     * binding.get("pose_lock_gate", 1.0) * block_scale)
            repel_change[:, combined] -= r_cov * binding["strength"] * (r_scale * r_delta)
            repel_count[:, combined] += 1.0
        return base + change / overlap.clamp_min_(1) + repel_change / repel_count.clamp_min_(1)
    return base + change / overlap.clamp_min_(1)


def graph_self_attention(q, k, v, options, attention):
    call_options = {"attn_precision": options.get("attn_precision"), "transformer_options": options}
    heads = options["n_heads"]
    layout = options["bone_prompt"]
    bindings, height, width = _active_bindings(q, options)
    if bindings and any(binding.get("track_latent_limb") for binding in bindings):
        k_unit = k.detach().float()
        k_unit = k_unit / k_unit.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        layout.setdefault("live_features", {})[(height, width)] = k_unit
    base = attention(q, k, v, heads, **call_options)
    if not bindings or bindings[0]["self_attention_strength"] == 0:
        return base
    routes = _routes(layout, bindings, height, width)
    output = base.clone()
    strength = (bindings[0]["self_attention_strength"] * bindings[0].get("gate", 1.0)
                * bindings[0].get("pose_lock_gate", 1.0))
    group_strengths = None
    groups = list(zip(routes["owned"], routes["allowed"]))
    if bindings[0].get("self_attention_scope", "neighbors") == "partition":
        groups = [(indices, indices) for indices in routes["owned"] + [routes["background"]]]
    elif bindings[0].get("self_attention_scope") == "person":
        groups = [(indices, indices) for indices in routes["person_groups"][:-1]]
    elif bindings[0].get("self_attention_scope") == "person_bg":
        person_groups = routes["person_groups"][:-1]
        if len(person_groups) <= 1:
            return base
        background = set(routes["person_groups"][-1])
        groups = [(indices, sorted(set(indices) | background)) for indices in person_groups if indices]
    elif bindings[0].get("self_attention_scope") == "bilateral_person":
        people = routes.get("person_ids", sorted({binding["person"] for binding in bindings}))
        person_regions = dict(zip(people, routes["person_groups"][:-1]))
        background = set(routes["person_groups"][-1])
        chain_map = routes.get("person_chain_cells", {})
        is_decoder = options["block"][0] == "output"
        if not is_decoder and bindings[0].get("decoder_focus", False):
            # 인코더/미들 블록에서는 OpenPose T-포즈가 무너지지 않도록 인물 단위 통합 및 약한 격리만 유지한다.
            if len(people) <= 1:
                return base
            groups = [(indices, sorted(set(indices) | background)) for indices in routes["person_groups"][:-1] if indices]
        else:
            dec_mult = 3.0 if len(people) > 1 else 2.5
            limb_str = ((strength * dec_mult).clamp_max(1.0) if torch.is_tensor(strength) else min(1.0, strength * dec_mult)) if is_decoder else strength
            torso_str = ((strength * 1.5).clamp_max(1.0) if torch.is_tensor(strength) else min(1.0, strength * 1.5)) if is_decoder else strength
            bg_str = ((strength * 2.0).clamp_max(1.0) if torch.is_tensor(strength) else min(1.0, strength * 2.0)) if is_decoder else strength
            head_map = routes.get("person_head_cells", {})
            bound_limb_cells = {
                idx for binding, owned in zip(bindings, routes["owned"])
                if binding.get("bone") in BONE_TO_CHAIN for idx in owned
            }
            groups = []
            group_strengths = []
            all_person_cells = set()
            for pid in people:
                p_set = set(person_regions[pid])
                all_person_cells |= p_set
                p_chains = chain_map.get(pid, {})
                all_limb_cells = set()
                for c_cells in p_chains.values():
                    all_limb_cells |= c_cells
                torso_head_set = p_set - all_limb_cells
                claimed = set()
                # 4개 사지 체인은 각각 자기 자신 + 몸통/머리 + 배경만 참조한다.
                # 해부학적 연결은 유지하면서 나머지 3개 사지(팔<->팔, 다리<->다리, 팔<->다리) 간 번짐을 차단한다.
                for cname in ("right_arm", "left_arm", "right_leg", "left_leg"):
                    c_cells = (p_chains.get(cname, set()) & p_set) - claimed
                    if not c_cells:
                        continue
                    allowed = c_cells | torso_head_set | background
                    groups.append((sorted(c_cells), sorted(allowed)))
                    group_strengths.append(limb_str)
                    claimed |= c_cells
                # 머리/헬멧 셀은 속성이 주입된 사지 본을 참조하지 않는다(어깨 연결은 유지하면서 바이저 색상 오염 방지).
                head_cells = (head_map.get(pid, set()) & p_set) - claimed
                if head_cells and bound_limb_cells:
                    head_allowed = (p_set - bound_limb_cells) | head_cells | background
                    groups.append((sorted(head_cells), sorted(head_allowed)))
                    group_strengths.append(limb_str)
                    claimed |= head_cells
                torso_rest = sorted(p_set - claimed)
                if torso_rest:
                    if bound_limb_cells and len(people) > 1:
                        # 다중 인물: 캐릭터 간 강한 분리(limb_str)와 몸통 경유 속성 중계 차단(torso_str)을 함께 적용한다.
                        torso_no_limb = sorted((p_set - bound_limb_cells) | set(torso_rest) | background)
                        torso_own_person = sorted(p_set | background)
                        loc_nl = attention(q[:, torso_rest], k[:, torso_no_limb], v[:, torso_no_limb], heads, **call_options)
                        loc_op = attention(q[:, torso_rest], k[:, torso_own_person], v[:, torso_own_person], heads, **call_options)
                        extra_str = (limb_str - torso_str).clamp_min(0.0) if torch.is_tensor(limb_str) else max(0.0, limb_str - torso_str)
                        output[:, torso_rest] = (
                            base[:, torso_rest]
                            + torso_str * (loc_nl - base[:, torso_rest])
                            + extra_str * (loc_op - base[:, torso_rest])
                        ).to(output.dtype)
                    elif bound_limb_cells:
                        torso_allowed = (p_set - bound_limb_cells) | set(torso_rest) | background
                        groups.append((torso_rest, sorted(torso_allowed)))
                        group_strengths.append(torso_str)
                    elif len(people) > 1:
                        groups.append((torso_rest, sorted(p_set | background)))
                        group_strengths.append(limb_str)
            # 디코더 블록에서 배경을 통한 2-hop 반사(속성 본 -> 배경 -> 다른 사지/인물)를 차단한다.
            # 자연스러운 조명·그림자를 위해 배경과 비지정 캐릭터 몸체 참조는 그대로 유지한다.
            if is_decoder and background and bound_limb_cells:
                bg_allowed = sorted(background | (all_person_cells - bound_limb_cells))
                groups.append((sorted(background), bg_allowed))
                group_strengths.append(bg_str)
    elif bindings[0].get("self_attention_scope") == "bone_person":
        people = routes.get("person_ids", sorted({binding["person"] for binding in bindings}))
        person_regions = dict(zip(people, routes["person_groups"][:-1]))
        background = set(routes["person_groups"][-1])
        all_bound = {index for owned in routes["owned"] for index in owned}
        groups = []
        for b_idx, (binding, owned) in enumerate(zip(bindings, routes["owned"])):
            if not owned:
                continue
            owned_set = set(owned)
            other_bound = all_bound - owned_set
            opposite = routes["opposite_cells"][b_idx]
            allowed = (set(person_regions[binding["person"]]) - other_bound - opposite) | owned_set
            if binding.get("person_read_background", True):
                allowed |= background
            groups.append((owned, sorted(allowed)))
        for person_id in people:
            neutral = sorted(set(person_regions[person_id]) - all_bound)
            if neutral:
                groups.append((neutral, sorted(set(neutral) | background)))
    elif bindings[0].get("self_attention_scope") in ("target", "target_read", "target_person_read"):
        isolated = []
        for binding, owned, (indices, weights) in zip(bindings, routes["owned"], routes["spatial"]):
            if not binding.get("isolate_self_attention") or not owned:
                continue
            threshold = binding.get("isolation_min_weight", 0.0)
            if threshold:
                eligible = {index for index, weight in zip(indices, weights) if weight >= threshold}
                owned = [index for index in owned if index in eligible]
            if owned:
                isolated.append((binding, owned))
        if not isolated:
            return base
        excluded = {index for _, indices in isolated for index in indices}
        rest = [index for index in range(q.shape[1]) if index not in excluded]
        scope = bindings[0]["self_attention_scope"]
        groups = [(indices, indices) for _, indices in isolated] if scope == "target" else []
        if scope == "target_person_read":
            people = routes.get("person_ids", sorted({binding["person"] for binding in bindings}))
            person_regions = dict(zip(people, routes["person_groups"][:-1]))
            background = set(routes["person_groups"][-1])
            groups = []
            for binding, indices in isolated:
                allowed = set(person_regions[binding["person"]]) | set(indices)
                if binding.get("person_read_background", True):
                    allowed |= background
                groups.append((indices, sorted(allowed)))
        if rest:
            groups.append((rest, rest))
    for g_idx, (indices, allowed) in enumerate(groups):
        if not indices:
            continue
        indices, allowed = list(indices), list(allowed)
        g_strength = group_strengths[g_idx] if group_strengths is not None else strength
        local = attention(q[:, indices], k[:, allowed], v[:, allowed], heads, **call_options)
        output[:, indices] = (base[:, indices] + g_strength * (local - base[:, indices])).to(output.dtype)
    return output
