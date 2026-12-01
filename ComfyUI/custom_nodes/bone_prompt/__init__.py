import hashlib
import json
import math
from pathlib import Path

import torch

import comfy.conds
from comfy.ldm.modules.attention import optimized_attention
from comfy.patcher_extension import WrappersMP
import folder_paths

from .core import inject_attention, isolate_self_attention, resolve_bindings
from .graph import attach_person_geometry, graph_cross_attention, graph_self_attention, prepare_graph_bindings, resolve_bias_phrase


LAYOUT_KEY = "bone_prompt_layout"
EMBEDDING_KEY = "bone_prompt_embeddings"
DEFAULT_BINDINGS = json.dumps([
    {"person": 0, "bone": "right_forearm", "text": "red steel gauntlet", "strength": 0.5},
    {"person": 1, "bone": "left_forearm", "text": "blue steel gauntlet", "strength": 0.5},
], indent=2)


def pose_path(pose_file):
    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / pose_file).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".json":
        raise ValueError("Pose file must be JSON inside ComfyUI/input.")
    return path


def sparse_cross_attention(q, k, v, extra_options):
    if extra_options.get("bone_prompt", {}).get("routing_mode") == "graph":
        return graph_cross_attention(q, k, v, extra_options, optimized_attention)
    return inject_attention(q, k, v, extra_options, optimized_attention)


def sparse_self_attention(q, k, v, extra_options):
    if extra_options.get("bone_prompt", {}).get("routing_mode") == "graph":
        return graph_self_attention(q, k, v, extra_options, optimized_attention)
    return isolate_self_attention(q, k, v, extra_options, optimized_attention)


def _align_reference_and_detect_attributes(t_tokens, r_tokens, e_target, e_ref):
    if not (isinstance(t_tokens, dict) and isinstance(r_tokens, dict) and "l" in t_tokens and "l" in r_tokens):
        return e_ref, None
    if e_target.shape[1] != e_ref.shape[1] or e_target.shape[1] < 4:
        return e_ref, None
    t_ids = [tok[0] for tok in t_tokens["l"][0]]
    r_ids = [tok[0] for tok in r_tokens["l"][0]]
    seq_len = min(len(t_ids), len(r_ids), e_target.shape[1])
    eos_id = 49407
    t_len = t_ids.index(eos_id) if eos_id in t_ids else seq_len
    r_len = r_ids.index(eos_id) if eos_id in r_ids else seq_len
    aligned = e_ref.clone()
    aligned_r_ids = list(r_ids[:seq_len])
    if t_len != r_len:
        # 길이 차이가 발생하기 직전의 마지막 공통 기준 토큰(예: 쉼표)을 찾는다.
        prefix_anchor = 0
        for idx_i in range(min(t_len, r_len)):
            if t_ids[idx_i] == r_ids[idx_i]:
                prefix_anchor = idx_i + 1
            elif idx_i + 1 < min(t_len, r_len) and t_ids[idx_i + 1] == r_ids[idx_i + 1]:
                continue
            else:
                break
        shift = r_len - t_len
        if shift > 0 and prefix_anchor < t_len:
            aligned[:, prefix_anchor] = e_ref[:, prefix_anchor:prefix_anchor + 1 + shift].mean(dim=1)
            count = min(seq_len - (prefix_anchor + 1), seq_len - (prefix_anchor + 1 + shift))
            aligned[:, prefix_anchor + 1:prefix_anchor + 1 + count] = (
                e_ref[:, prefix_anchor + 1 + shift:prefix_anchor + 1 + shift + count]
            )
            for offset_i in range(count):
                aligned_r_ids[prefix_anchor + 1 + offset_i] = r_ids[prefix_anchor + 1 + shift + offset_i]
        elif shift < 0 and prefix_anchor < r_len:
            count = min(seq_len - (prefix_anchor - shift), seq_len - prefix_anchor)
            aligned[:, prefix_anchor - shift:prefix_anchor - shift + count] = (
                e_ref[:, prefix_anchor:prefix_anchor + count]
            )
            for offset_i in range(count):
                aligned_r_ids[prefix_anchor - shift + offset_i] = r_ids[prefix_anchor + offset_i]
    if t_len + 1 < seq_len:
        aligned[:, t_len + 1:] = e_target[:, t_len + 1:]
    diff_positions = [i for i in range(1, min(t_len, seq_len)) if t_ids[i] != aligned_r_ids[i]]
    if not diff_positions:
        return aligned, None
    counts = {}
    for pos in diff_positions:
        counts[t_ids[pos]] = counts.get(t_ids[pos], 0) + 1
    max_count = max(counts.values())
    if max_count > 1:
        attr_indices = [pos for pos in diff_positions if counts[t_ids[pos]] == max_count]
    else:
        attr_indices = diff_positions
    return aligned, attr_indices


def _cross_gate(t, binding):
    start, end = binding["cross_start_sigma"], binding["cross_end_sigma"]
    gate = (t <= start) & (t >= end)
    fade = binding.get("cross_fade", 0.0)
    fade_start = binding.get("cross_fade_start_sigma", start)
    width = (fade_start - end) * fade
    if width > 0:
        enter = ((fade_start - t) / width).clamp(0, 1)
        leave = ((t - end) / width).clamp(0, 1)
        weight = torch.minimum(enter, leave)
        gate = weight * weight * (3 - 2 * weight)
    return gate.reshape(-1, 1, 1)


def _reference_mix(t, binding):
    start = binding["reference_mix_start_sigma"]
    end = binding["cross_end_sigma"]
    progress = ((start - t) / (start - end)).clamp(0, 1).reshape(-1, 1, 1)
    return binding["reference_direct_mix"] + progress * (
        binding["reference_direct_mix_end"] - binding["reference_direct_mix"])


def _pose_lock_gate(t, binding):
    start = binding["pose_lock_start_sigma"]
    end = binding["pose_lock_end_sigma"]
    progress = ((start - t) / max(start - end, 1e-6)).clamp(0, 1)
    gate = progress * progress * (3 - 2 * progress)
    return gate.reshape(-1, 1, 1)


def apply_bone_context(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs):
    layout = kwargs.pop(LAYOUT_KEY, None)
    embeddings = kwargs.pop(EMBEDDING_KEY, None)
    if layout is not None:
        transformer_options = transformer_options.copy()
        bindings = []
        for binding in layout:
            item = binding.copy()
            if "start_sigma" in binding:
                item["gate"] = ((t <= binding["start_sigma"]) & (t >= binding["end_sigma"])).reshape(-1, 1, 1)
            if "cross_start_sigma" in binding:
                item["cross_gate"] = _cross_gate(t, binding)
            if "pose_lock_end_sigma" in binding:
                item["pose_lock_gate"] = _pose_lock_gate(t, binding)
            if "reference_direct_mix_end" in binding:
                item["reference_direct_mix_value"] = _reference_mix(t, binding)
            bindings.append(item)
        transformer_options["bone_prompt"] = {
            "base_tokens": c_crossattn.shape[1],
            "bone_tokens": embeddings.shape[1],
            "bindings": bindings,
        }
        if layout[0].get("routing_mode") == "graph":
            transformer_options["bone_prompt"].update(routing_mode="graph", route_cache={}, live_features={})
        c_crossattn = torch.cat((c_crossattn, embeddings.to(c_crossattn)), dim=1)
    return executor(x, t, c_concat=c_concat, c_crossattn=c_crossattn, control=control,
                    transformer_options=transformer_options, **kwargs)


def _unpadded_indices(tokens):
    ends = []
    for name in ("l", "g"):
        if name not in tokens or len(tokens[name]) != 1:
            raise ValueError("trim_padding requires single-block SDXL tokens.")
        ids = [token[0] for token in tokens[name][0]]
        if not all(isinstance(token, int) for token in ids) or 49407 not in ids:
            raise ValueError("trim_padding requires standard CLIP tokens.")
        ends.append(ids.index(49407))
    if ends[0] != ends[1]:
        raise ValueError("trim_padding requires aligned SDXL end tokens.")
    return list(range(ends[0] + 1))


def _content_token_indices(tokens):
    ends = []
    for name in ("l", "g"):
        if name not in tokens or len(tokens[name]) != 1:
            raise ValueError("content_focus requires single-block SDXL tokens.")
        ids = [token[0] for token in tokens[name][0]]
        if not all(isinstance(token, int) for token in ids) or 49407 not in ids:
            raise ValueError("content_focus requires standard CLIP tokens.")
        ends.append(ids.index(49407))
    if ends[0] != ends[1]:
        raise ValueError("content_focus requires aligned SDXL end tokens.")
    if ends[0] <= 1:
        raise ValueError("content_focus requires at least one content token.")
    return list(range(1, ends[0]))


def encode_bindings(clip, conditioning, bindings):
    states = [(embedding, metadata.copy(), [], []) for embedding, metadata in conditioning]
    for binding in bindings:
        t_tokens = clip.tokenize(binding["text"])
        r_tokens = clip.tokenize(binding["reference_text"]) if "reference_text" in binding else None
        for text_key in ("text", "reference_text"):
            if text_key not in binding:
                continue
            tokens = t_tokens if text_key == "text" else r_tokens
            encoded = clip.encode_from_tokens_scheduled(tokens)
            indices = binding.get("token_indices" if text_key == "text" else "reference_token_indices")
            if text_key == "text" and binding.get("trim_padding"):
                indices = _unpadded_indices(tokens)
            if indices is not None:
                selected = []
                for embedding, schedule in encoded:
                    if max(indices) >= embedding.shape[1]:
                        raise ValueError(f"Bone {text_key} token index exceeds encoded length {embedding.shape[1]}.")
                    selected.append((embedding[:, indices], schedule))
                encoded = selected
            next_states = []
            for base, metadata, chunks, layout in states:
                for embedding, schedule in encoded:
                    start = max(metadata.get("start_percent", 0.0), schedule.get("start_percent", 0.0))
                    end = min(metadata.get("end_percent", 1.0), schedule.get("end_percent", 1.0))
                    if start >= end:
                        continue
                    if embedding.shape[-1] != base.shape[-1]:
                        raise ValueError("Bone CLIP and scene conditioning must use the same text encoder.")
                    meta = metadata.copy()
                    if "start_percent" in metadata or "start_percent" in schedule:
                        meta["start_percent"] = start
                    if "end_percent" in metadata or "end_percent" in schedule:
                        meta["end_percent"] = end
                    offset = sum(chunk.shape[1] for chunk in chunks)
                    chunk_emb = embedding
                    if text_key == "text":
                        next_layout = layout + [{
                            "person": binding["person"], "bone": binding["bone"],
                            "points": binding["points"], "strength": binding["strength"],
                            "start": offset, "end": offset + chunk_emb.shape[1],
                        }]
                        next_layout[-1].update({
                            key: binding[key]
                            for key in (
                                "min_grid_size",
                                "start_sigma",
                                "end_sigma",
                                "competition_strength",
                                "query_mode",
                                "block_types",
                                "tube_points",
                                "unbound_points",
                                "attribute_strength",
                            )
                            if key in binding
                        })
                    else:
                        attr_indices = None
                        if binding.get("token_indices") is None and binding.get("reference_token_indices") is None and chunks:
                            chunk_emb, attr_indices = _align_reference_and_detect_attributes(
                                t_tokens, r_tokens, chunks[-1], embedding
                            )
                        updated_item = {
                            **layout[-1],
                            "reference_start": offset,
                            "reference_end": offset + chunk_emb.shape[1],
                        }
                        if attr_indices:
                            updated_item["attribute_indices"] = attr_indices
                        next_layout = layout[:-1] + [updated_item]
                    next_states.append((base, meta, chunks + [chunk_emb], next_layout))
            states = next_states
        if "opposite_points" in binding:
            for _, _, _, layout in states:
                layout.append({**layout[-1], "bone": binding["opposite_bone"], "points": binding["opposite_points"],
                               "strength": -binding["opposite_strength"], "competition_strength": 0})
    result = []
    for base, metadata, chunks, layout in states:
        model_conds = metadata.get("model_conds", {}).copy()
        # 텍스트 텐서는 모델 패처가 아닌 일반 conditioning 내부에 보관한다.
        model_conds[EMBEDDING_KEY] = comfy.conds.CONDRegular(torch.cat([
            chunk.to(base).expand(base.shape[0], -1, -1) for chunk in chunks
        ], dim=1))
        model_conds[LAYOUT_KEY] = comfy.conds.CONDConstant(layout)
        metadata["model_conds"] = model_conds
        result.append([base, metadata])
    return result


def _auto_novelty_profile(embedding, base, temperature=4.0):
    emb_f = embedding[0].float()
    base_f = base[0].float().to(emb_f.device)
    emb_n = emb_f / emb_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    base_n = base_f / base_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    max_sim = (emb_n @ base_n.T).max(dim=-1).values
    novelty = (1.0 - max_sim).clamp(min=0.0, max=1.0)
    biases = tuple(round(float(v), 4) for v in (temperature * (novelty - novelty.mean())).tolist())
    novelty_factor = float(novelty.max().item()) if novelty.numel() else 1.0
    return biases, novelty_factor


def _build_shared_ref_tokens(tokens, keep_positions):
    """BOS + 공유 토큰 + EOS + PAD만으로 구성된 causal-clean 77토큰 SDXL 토큰 딕셔너리를 생성한다."""
    clean = {}
    for name, chunks in tokens.items():
        orig = chunks[0]
        bos = orig[0]
        eos_idx = [tok[0] for tok in orig].index(49407)
        eos = orig[eos_idx]
        pad = orig[-1]
        seq = [bos] + [orig[pos] for pos in keep_positions] + [eos]
        while len(seq) < len(orig):
            seq.append(pad)
        clean[name] = [seq[:len(orig)]]
    return clean


_CAUSAL_STOPWORDS = frozenset({
    "a", "an", "the", "to", "of", "in", "on", "at", "by", "for", "with", "from",
    "and", "or", "as", "into", "onto", "over", "under", "around", "about", "is", "are",
    ",", ".", ":", ";", "-",
})


def _group_bpe_words(tokens, content_indices, clip=None):
    hf_tok = getattr(getattr(getattr(clip, "tokenizer", None), "clip_l", None), "tokenizer", None)
    if hf_tok is None or not hasattr(hf_tok, "convert_ids_to_tokens") or "l" not in tokens:
        return [([idx], None) for idx in content_indices]
    ids = [tok[0] for tok in tokens["l"][0]]
    groups = []
    cur_indices = []
    cur_pieces = []
    for pos_i, idx in enumerate(content_indices):
        raw = hf_tok.convert_ids_to_tokens(ids[idx])
        cur_indices.append(idx)
        cur_pieces.append(raw or "")
        if (raw and raw.endswith("</w>")) or pos_i == len(content_indices) - 1:
            word = "".join(cur_pieces).replace("</w>", "").strip().lower()
            groups.append((cur_indices, word))
            cur_indices = []
            cur_pieces = []
    return groups


def _shared_token_positions(tokens, embedding, base, threshold=0.5, clip=None):
    content_indices = _content_token_indices(tokens)
    emb_f = embedding[0, content_indices].float()
    base_f = base[0].float().to(emb_f.device)
    emb_n = emb_f / emb_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    base_n = base_f / base_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    max_sim = (emb_n @ base_n.T).max(dim=-1).values
    sim_by_idx = dict(zip(content_indices, max_sim.tolist()))
    shared_words = []
    novel_all = []
    novel_content = []
    for word_indices, word in _group_bpe_words(tokens, content_indices, clip=clip):
        word_sim = sum(sim_by_idx[idx] for idx in word_indices) / len(word_indices)
        if word_sim >= threshold:
            shared_words.append((word_indices, word))
        else:
            for idx in word_indices:
                pair = (idx, 1.0 - sim_by_idx[idx])
                novel_all.append(pair)
                if word not in _CAUSAL_STOPWORDS:
                    novel_content.append(pair)
    # causal-clean 공유 참조 프롬프트 양 끝에 고립된 기능어(전치사/관사 등)를 제거한다.
    while shared_words and shared_words[0][1] in _CAUSAL_STOPWORDS:
        shared_words.pop(0)
    while shared_words and shared_words[-1][1] in _CAUSAL_STOPWORDS:
        shared_words.pop()
    shared = tuple(idx for word_indices, _ in shared_words for idx in word_indices)
    novel_pairs = tuple(novel_content) if novel_content else tuple(novel_all)
    return shared, novel_pairs


def _self_contrast_profile(tokens, embedding, base, threshold=0.5, odds=2.5):
    content_indices = _content_token_indices(tokens)
    seq_len = embedding.shape[1]
    emb_f = embedding[0, content_indices].float()
    base_f = base[0].float().to(emb_f.device)
    emb_n = emb_f / emb_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    base_n = base_f / base_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    max_sim = (emb_n @ base_n.T).max(dim=-1).values
    novel_pairs = [(index, 1.0 - sim) for index, sim in zip(content_indices, max_sim.tolist()) if sim < threshold]
    if not novel_pairs:
        return (), ()
    k_novel = len(novel_pairs)
    cal_bias = math.log(max(1, seq_len - k_novel) / k_novel) + math.log(odds)
    mean_nov = sum(nov for _, nov in novel_pairs) / k_novel
    pos_biases = [0.0] * seq_len
    for index, nov in novel_pairs:
        pos_biases[index] = round(cal_bias + 1.5 * (nov - mean_nov), 4)
    return tuple(index for index, _ in novel_pairs), tuple(pos_biases)


def encode_graph_bindings(clip, conditioning, bindings):
    states = [(embedding, metadata.copy(), [], {}) for embedding, metadata in conditioning]
    contexts = [(binding["text"], tuple(binding["token_indices"]) if "token_indices" in binding else None,
                 binding.get("trim_padding", False),
                 binding.get("content_focus", False) or binding.get("auto_contrast", False))
                for binding in bindings]
    by_identity = {(binding["person"], binding["bone"]): (binding, context)
                   for binding, context in zip(bindings, contexts)}
    unique_contexts = list(dict.fromkeys(contexts))
    null_key = ("", None, False, False)
    if any(binding.get("null_contrast") for binding in bindings) and null_key not in unique_contexts:
        unique_contexts.append(null_key)
    context_tokens = {}
    for text, indices, trim_padding, content_focus in unique_contexts:
        tokens = clip.tokenize(text)
        context_tokens[(text, indices, trim_padding, content_focus)] = tokens
        encoded = clip.encode_from_tokens_scheduled(tokens)
        if content_focus:
            selected_indices = _content_token_indices(tokens)
        elif trim_padding:
            selected_indices = _unpadded_indices(tokens)
        else:
            selected_indices = indices
        if selected_indices is not None:
            selected = []
            for embedding, schedule in encoded:
                if max(selected_indices) >= embedding.shape[1]:
                    raise ValueError(f"Graph token index exceeds encoded length {embedding.shape[1]}.")
                selected.append((embedding[:, list(selected_indices)], schedule))
            encoded = selected
        next_states = []
        for base, metadata, chunks, spans in states:
            for embedding, schedule in encoded:
                start = max(metadata.get("start_percent", 0), schedule.get("start_percent", 0))
                end = min(metadata.get("end_percent", 1), schedule.get("end_percent", 1))
                if start >= end:
                    continue
                if embedding.shape[-1] != base.shape[-1]:
                    raise ValueError("Bone CLIP and scene conditioning must use the same text encoder.")
                meta = metadata.copy()
                if "start_percent" in metadata or "start_percent" in schedule:
                    meta["start_percent"] = start
                if "end_percent" in metadata or "end_percent" in schedule:
                    meta["end_percent"] = end
                offset = sum(chunk.shape[1] for chunk in chunks)
                next_states.append((base, meta, chunks + [embedding],
                                    {**spans, (text, indices, trim_padding, content_focus): (offset, offset + embedding.shape[1])}))
        states = next_states
    result = []
    for base, metadata, chunks, spans in states:
        layout = []
        auto_profiles = {}
        self_contrast_cache = {}
        causal_ref_spans = {}
        extra_chunks = []
        base_chunk_len = sum(chunk.shape[1] for chunk in chunks)
        full_chunks = torch.cat([
            chunk.to(base).expand(base.shape[0], -1, -1) for chunk in chunks
        ], dim=1)
        for binding, context in zip(bindings, contexts):
            item = {key: binding[key] for key in (
                "person", "bone", "points", "strength", "radius", "route_offset", "route_offset_local", "joint_falloff", "focus_sigma", "focus_position", "focus_gain", "focus_side", "focus_side_sigma", "route_samples", "route_min_weight", "normalize_route_weights", "track_latent_limb", "joints", "routing_mode",
                "min_grid_size", "block_types", "start_sigma", "end_sigma", "cross_start_sigma", "cross_end_sigma", "cross_fade", "cross_fade_start_sigma", "pose_lock_start_sigma", "pose_lock_end_sigma", "self_attention_strength",
                "self_attention_scope", "isolate_self_attention", "isolation_min_weight", "person_read_background",
                "person_bounds",
                "person_segments", "person_torso", "person_chains", "person_head_segments", "unbound_person_geometry", "opposite_segment", "own_chain_segments", "opposite_chain_segments",
                "overlap_mode",
                "token_bias", "token_bias_indices", "auto_contrast",
                "self_contrast", "self_contrast_odds", "self_contrast_threshold", "causal_contrast", "causal_novel_bias", "decoder_focus", "anti_bleed",
                "delta_scale", "delta_gain_limit", "reference_direct_mix", "reference_direct_mix_end", "reference_mix_start_sigma",
                "reference_attention", "reference_delta_tokens", "reference_delta_normalization", "reference_baseline_tokens",
            ) if key in binding}
            item["start"], item["end"] = spans[context]
            if binding.get("auto_contrast"):
                if context not in auto_profiles:
                    auto_profiles[context] = _auto_novelty_profile(
                        full_chunks[:, item["start"]:item["end"]], base
                    )
                item["auto_token_biases"], item["auto_novelty_factor"] = auto_profiles[context]
            elif binding.get("self_contrast"):
                cache_key = (context, binding.get("self_contrast_threshold", 0.5), binding.get("self_contrast_odds", 2.5))
                if cache_key not in self_contrast_cache:
                    self_contrast_cache[cache_key] = _self_contrast_profile(
                        context_tokens[context],
                        full_chunks[:, item["start"]:item["end"]],
                        base,
                        threshold=cache_key[1],
                        odds=cache_key[2],
                    )
                item["self_contrast_indices"], item["self_contrast_pos_biases"] = self_contrast_cache[cache_key]
            elif binding.get("causal_contrast"):
                threshold = binding.get("self_contrast_threshold", 0.5)
                shared, novel_pairs = _shared_token_positions(
                    context_tokens[context], full_chunks[:, item["start"]:item["end"]], base,
                    threshold=threshold, clip=clip,
                )
                if not novel_pairs:
                    item["reference_start"], item["reference_end"] = item["start"], item["end"]
                else:
                    ref_tokens = _build_shared_ref_tokens(context_tokens[context], shared)
                    ref_sig = tuple(
                        (enc, tuple(tok[0] for tok in chunks_e[0]))
                        for enc, chunks_e in sorted(ref_tokens.items())
                    )
                    if ref_sig not in causal_ref_spans:
                        ref_encoded = clip.encode_from_tokens_scheduled(ref_tokens)
                        ref_emb = ref_encoded[0][0].to(base).expand(base.shape[0], -1, -1)
                        ref_offset = base_chunk_len + sum(c.shape[1] for c in extra_chunks)
                        extra_chunks.append(ref_emb)
                        causal_ref_spans[ref_sig] = (ref_offset, ref_offset + ref_emb.shape[1])
                    item["reference_start"], item["reference_end"] = causal_ref_spans[ref_sig]
                    causal_bias = binding.get("causal_novel_bias", 1.1)
                    if causal_bias > 0 and "token_bias_indices" not in item:
                        seq_len = item["end"] - item["start"]
                        sq = [nov * nov for _, nov in novel_pairs]
                        mean_sq = max(sum(sq) / len(sq), 1e-6)
                        biases = [0.0] * seq_len
                        for (idx, _), nov_sq in zip(novel_pairs, sq):
                            biases[idx] = round(causal_bias * (nov_sq / mean_sq), 4)
                        item["auto_token_biases"] = tuple(biases)
                item["reference_token_bias"] = 0
                item["reference_token_bias_indices"] = []
                item["reference_attention"] = "independent"
            if "token_bias_indices" in item and max(item["token_bias_indices"]) >= item["end"] - item["start"]:
                raise ValueError("Graph token_bias_indices exceed the attended context length after token selection.")
            if "reference_delta_tokens" in item and max(item["reference_delta_tokens"]) >= item["end"] - item["start"]:
                raise ValueError("Graph reference_delta_tokens exceed the attended context length after token selection.")
            if "reference_binding" in binding:
                reference, ref_context = by_identity[binding["reference_binding"]]
                item["reference_start"], item["reference_end"] = spans[ref_context]
                if ("reference_baseline_tokens" in item
                        and max(item["reference_baseline_tokens"]) >= item["reference_end"] - item["reference_start"]):
                    raise ValueError("Graph reference_baseline_tokens exceed the reference context length.")
                item["reference_token_bias"] = reference.get("token_bias", 0)
                item["reference_token_bias_indices"] = reference.get("token_bias_indices", []).copy()
                if (item["reference_attention"] == "target"
                        and "reference_baseline_tokens" not in item
                        and item["end"] - item["start"] != item["reference_end"] - item["reference_start"]):
                    raise ValueError("Graph target reference_attention requires equal target/reference context lengths.")
            elif binding.get("null_contrast"):
                item["reference_start"], item["reference_end"] = spans[null_key]
                item["reference_token_bias"] = 0
                item["reference_token_bias_indices"] = []
                item["reference_attention"] = "independent"
            layout.append(item)
        all_chunks = torch.cat([full_chunks] + extra_chunks, dim=1) if extra_chunks else full_chunks
        model_conds = metadata.get("model_conds", {}).copy()
        model_conds[EMBEDDING_KEY] = comfy.conds.CONDRegular(all_chunks)
        model_conds[LAYOUT_KEY] = comfy.conds.CONDConstant(layout)
        metadata["model_conds"] = model_conds
        result.append([base, metadata])
    return result


class BonePromptInject:
    @classmethod
    def INPUT_TYPES(cls):
        root = Path(folder_paths.get_input_directory())
        files = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                       if p.is_file() and p.suffix.lower() == ".json")
        return {"required": {
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "positive": ("CONDITIONING",),
            "pose_file": (files,),
            "bindings_json": ("STRING", {"multiline": True, "default": DEFAULT_BINDINGS}),
            "samples_per_bone": ("INT", {"default": 8, "min": 2, "max": 256}),
            "confidence_threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "positive")
    FUNCTION = "inject"
    CATEGORY = "model/patch/unet"
    DESCRIPTION = "Experimental training-free SDXL bone conditioning. routing_mode=graph (graph_v3) directly blends each bone's text attention at local queries and normalizes overlaps. Identical contexts batch local queries (grouped_contexts_v1), preserving per-bone weights and gates. overlap_mode=nearest routes each covered cell to its closest bone; default blend mixes same-person bones in overlaps. Optional token_indices select contextual attribute tokens without changing the text. token_bias adds an attention-logit bias to token_bias_indices in the attended context, preserving the other tokens. token_bias_text optionally resolves a unique phrase in both SDXL tokenizers (token_bias_text_v1). Optional reference_binding=[person,bone] injects a contrast against an existing binding; delta_scale (default0.5) limits contrast RMS relative to scene attention, with gain capped at4. Optional reference_attention=target shares target attention weights for token-aligned value contrasts and requires equal sequence lengths; default independent uses separately normalized target/reference attention. Self-attention defaults to joint neighbors with native background; self_attention_scope=partition softly mixes native attention with independent bone/background groups (self_dtype_fix_v1). strength and self_attention_strength (default 0.12) are fractions 0..1; radius sets normalized coverage; joint_falloff optionally tapers cross-attention near bone endpoints (joint_falloff_v1); route_samples optionally estimates subcell coverage for nearest routing (subcell_routes_v1). Graph bindings share schedule, block selection, self-attention strength and overlap_mode. Default delta retains target/reference feature injection. Use both outputs in the base sampling path."

    def inject(self, model, clip, positive, pose_file, bindings_json, samples_per_bone, confidence_threshold):
        config = model.get_model_object("model_config").unet_config
        if config.get("context_dim") != 2048 or config.get("use_temporal_attention", False):
            raise ValueError("BonePromptInject currently supports SDXL/Pony 2D U-Net models.")
        patches = model.model_options.get("transformer_options", {}).get("patches_replace", {})
        if patches.get("attn2"):
            raise ValueError("BonePromptInject cannot replace an existing attn2 replacement. Use a separate model branch.")
        for _, metadata in positive:
            if "mask" in metadata or "area" in metadata:
                raise ValueError("BonePromptInject uses full-frame coordinates; masked or cropped scene conditioning is unsupported.")
            if LAYOUT_KEY in metadata.get("model_conds", {}):
                raise ValueError("Add all bone bindings to one BonePromptInject node.")
        with pose_path(pose_file).open(encoding="utf-8") as source:
            pose = json.load(source)
        config_bindings = json.loads(bindings_json)
        bindings = resolve_bindings(pose, config_bindings, samples_per_bone, confidence_threshold)
        graph = bindings[0].get("routing_mode") == "graph"
        if graph:
            if patches.get("attn1"):
                raise ValueError("Graph bone routing cannot replace an existing attn1 replacement.")
            for source in config_bindings:
                if "token_bias_text" in source:
                    if "token_bias_indices" in source or "token_indices" in source:
                        raise ValueError("token_bias_text cannot be combined with token index selection.")
                    resolved_bias = resolve_bias_phrase(clip, source["text"], source["token_bias_text"])
                    if source.get("content_focus", False) or source.get("auto_contrast", False):
                        resolved_bias = [index - 1 for index in resolved_bias]
                    source["token_bias_indices"] = resolved_bias
            bindings = prepare_graph_bindings(bindings, config_bindings)
            if (bindings[0]["self_attention_scope"] in ("person", "person_bg", "bilateral_person", "target_person_read", "bone_person")
                    or any(binding.get("track_latent_limb") or binding.get("anti_bleed") for binding in bindings)):
                attach_person_geometry(
                    bindings, pose, confidence_threshold,
                    include_unbound=(bindings[0]["self_attention_scope"] in ("person_bg", "bilateral_person", "target_person_read", "bone_person")
                                     or any(binding.get("track_latent_limb") or binding.get("anti_bleed") for binding in bindings)),
                )
        if any("start_percent" in binding or "end_percent" in binding or "cross_start_percent" in binding or binding.get("pose_lock_percent", 0) > 0 for binding in bindings):
            sampling = model.get_model_object("model_sampling")
            for binding in bindings:
                if "start_percent" in binding or "end_percent" in binding:
                    binding["start_sigma"] = sampling.percent_to_sigma(binding.get("start_percent", 0.0))
                    binding["end_sigma"] = sampling.percent_to_sigma(binding.get("end_percent", 1.0))
                if binding.get("pose_lock_percent", 0) > 0:
                    binding["pose_lock_start_sigma"] = float(sampling.sigma_max)
                    binding["pose_lock_end_sigma"] = float(sampling.percent_to_sigma(binding["pose_lock_percent"]))
                if "cross_start_percent" in binding:
                    binding["cross_start_sigma"] = sampling.percent_to_sigma(binding["cross_start_percent"])
                    binding["cross_end_sigma"] = sampling.percent_to_sigma(binding["cross_end_percent"])
                    if "reference_direct_mix_end" in binding:
                        binding["reference_mix_start_sigma"] = (float(sampling.sigma_max)
                            if binding["cross_start_percent"] == 0 else binding["cross_start_sigma"])
                        if binding["reference_mix_start_sigma"] <= binding["cross_end_sigma"]:
                            raise ValueError("Graph reference mix requires a nonzero sigma window.")
                    if binding["cross_start_percent"] == 0 and binding.get("cross_fade", 0) > 0:
                        binding["cross_fade_start_sigma"] = float(sampling.sigma_max)
        positive = encode_graph_bindings(clip, positive, bindings) if graph else encode_bindings(clip, positive, bindings)
        patched = model.clone()
        patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "bone_prompt", apply_bone_context)
        patch_attn1 = not patches.get("attn1")
        for kind in ("input", "output"):
            count = len(model.get_model_object(f"diffusion_model.{kind}_blocks"))
            for index in range(count):
                patched.set_model_attn2_replace(sparse_cross_attention, kind, index)
                if patch_attn1:
                    patched.set_model_attn1_replace(sparse_self_attention, kind, index)
        patched.set_model_attn2_replace(sparse_cross_attention, "middle", 0)
        if patch_attn1:
            patched.set_model_attn1_replace(sparse_self_attention, "middle", 0)
        return patched, positive

    @classmethod
    def IS_CHANGED(cls, pose_file, **kwargs):
        return hashlib.sha256(pose_path(pose_file).read_bytes()).hexdigest()


NODE_CLASS_MAPPINGS = {"BonePromptInject": BonePromptInject}
NODE_DISPLAY_NAME_MAPPINGS = {"BonePromptInject": "Bone Prompt Inject (Experimental SDXL)"}

