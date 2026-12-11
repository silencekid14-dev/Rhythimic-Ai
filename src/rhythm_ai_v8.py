import json
import os
import random
import time

MEMORY_FILE = "rhythm_memory_v8.json"

DEFAULT_WEIGHTS = {
    'h': 16.0, 'k': 16.0, 't': 16.0, 'y': 16.0, 'p': 16.0, 'b': 16.0, 'd': 16.0, 'g': 16.0,
    'l': 8.0, 'm': 8.0, 'n': 8.0, 's': 8.0, 'r': 8.0, 'v': 8.0, 'w': 8.0, 'z': 8.0, 'f': 8.0, 'c': 8.0,
    'a': 4.0, 'e': 4.0, 'i': 2.0, 'o': 6.0, 'u': 2.0,
    ' ': 0.0
}

QUESTION_STARTERS = {
    "who", "what", "when", "where", "why", "how",
    "are", "is", "do", "does", "did", "can", "could",
    "will", "would", "should", "have", "has", "had",
    "you", "sup", "whats", "wanna", "gonna"
}

WEAK_OR_INCOMPLETE = {
    "to", "the", "a", "an", "and", "or", "in", "on", "at", "for", "with",
    "my", "your", "is", "are", "was", "were", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "can", "could", "should",
    "about", "from", "into", "of", "that", "which", "who", "whom", "whose",
    "if", "because", "while", "when", "where", "than", "as", "but", "so",
    "im", "ive", "youre", "hes", "shes", "theyre", "we", "i", "he", "she", "they",
    "by", "pc", "tv", "sci", "fi", "it", "this", "these", "those", "very", "just",
    "really", "pretty", "quite", "too", "also", "even", "still", "yet", "already"
}

VALID_SINGLE_REPLIES = {
    "hi", "hey", "yo", "hello", "sup", "bye", "later", "thanks", "sorry",
    "okay", "sure", "definitely", "totally", "awesome", "nice", "cool",
    "great", "amazing", "starving", "morning", "night", "anytime", "yes", "no"
}

POS_WORDS = {
    "good", "great", "awesome", "nice", "cool", "happy", "glad", "love", "loved",
    "amazing", "best", "fun", "super", "productive", "well", "fine", "okay",
    "thanks", "thank", "welcome", "smooth", "smoothly", "incredible", "perfectly",
    "ready", "fresh", "warm", "sunny", "clean", "excited", "yes", "yeah", "enjoy",
    "proud", "chill", "relaxing", "great"
}

NEG_WORDS = {
    "sick", "tired", "sleepy", "sad", "bad", "hurt", "hurts", "sore", "stressed",
    "stress", "bored", "hungry", "starving", "hard", "hardest", "tricky", "bug",
    "stuck", "late", "sorry", "missed", "impossible", "problem", "worries", "no",
    "not", "never", "havent", "wont", "cant", "couldnt", "cold", "rain", "pain",
    "exhausted", "lonely", "anxious", "upset", "down", "rough", "awful", "terrible",
    "headache", "fever", "weak", "drained", "overwhelmed", "frustrated", "angry"
}

# Empathetic / supportive markers for replies that appropriately respond to negative states
EMPATHY_WORDS = {
    "hope", "feel", "better", "soon", "rest", "easy", "care", "sorry", "hear",
    "here", "need", "anything", "drink", "water", "sleep", "relax", "breathe",
    "tough", "rough", "hang", "step", "break", "recharge", "mind", "talk"
}

GREETING_WORDS = {"hi", "hey", "yo", "hello", "sup", "morning", "night"}

def load_brain():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            data.setdefault("self_play_cycles", 0)
            data.setdefault("reply_bank", [])
            data.setdefault("real_words", [])
            data.setdefault("word_transitions", {})
            data.setdefault("word_starters", [])
            data.setdefault("word_enders", [])
            data.setdefault("pair_links", {})
            data.setdefault("phrase_modes", {})
            data.setdefault("phrase_polarities", {})
            return data
    return {
        "weights": DEFAULT_WEIGHTS.copy(),
        "reply_bank": [],
        "real_words": [],
        "word_transitions": {},
        "word_starters": [],
        "word_enders": [],
        "pair_links": {},
        "phrase_modes": {},
        "phrase_polarities": {},
        "self_play_cycles": 0
    }

def save_brain(brain):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(brain, f, indent=2)

def clean_text(text):
    return " ".join("".join(c for c in text.lower() if c.isalpha() or c == " ").split())

def is_complete_thought(clean_str):
    words = clean_str.split()
    if not words:
        return False
    if len(words) == 1:
        return words[0] in VALID_SINGLE_REPLIES
    if words[-1] in WEAK_OR_INCOMPLETE:
        return False
    if len(words) == 2:
        if words[0] in QUESTION_STARTERS and words[1] in {"you", "i", "we", "they", "it", "he", "she"}:
            return False
        if words[0] in {"in", "on", "at", "by", "for", "with", "from", "to", "of", "if", "as", "than"}:
            return False
    return True

def detect_polarity(clean_str):
    """Computes harmonic emotional charge in [-1.0, +1.0], accounting for empathetic/supportive replies."""
    words = clean_str.split()
    if not words:
        return 0.0
    score = 0.0
    has_neg = any(w in NEG_WORDS for w in words)
    has_empathy = any(w in EMPATHY_WORDS for w in words)

    for w in words:
        if w in NEG_WORDS:
            score -= 1.2
        elif w in POS_WORDS:
            # Words like "better" or "well" inside "hope you feel better" are supportive, not celebratory
            if has_empathy and w in {"better", "well", "good", "okay", "fine"}:
                score -= 0.4
            else:
                score += 1.0

    # Pure supportive phrases ("take it easy", "get some rest", "im here if you need to talk") carry supportive negative-matching charge
    if has_empathy and not any(w in {"awesome", "amazing", "great", "congrats", "fun", "excited"} for w in words):
        score -= 0.7

    return round(max(-1.0, min(1.0, score / max(1.0, len(words) * 0.45))), 2)

def is_empathetic_reply(clean_str):
    words = set(clean_str.split())
    if words <= GREETING_WORDS or any(g in words for g in {"hey man", "yo whats up"}):
        return False
    if len(words & EMPATHY_WORDS) >= 1 and not (words & {"awesome", "amazing", "nice", "cool", "congrats", "fun"}):
        return True
    if len(words & NEG_WORDS) >= 1:
        return True
    return False

def detect_direction(raw_text, clean_str, wave):
    raw_stripped = raw_text.strip()
    words = clean_str.split()
    if not words:
        return "FALLING"

    if "?" in raw_stripped:
        return "RISING"
    if words[0] in QUESTION_STARTERS and len(words) >= 2:
        if words[0] == "you" and len(words) > 2 and words[1] in {"are", "look", "seem", "got", "did"}:
            return "FALLING"
        return "RISING"

    non_space = [v for v in wave if v > 0]
    if len(non_space) >= 4:
        start_avg = sum(non_space[:2]) / 2.0
        end_avg = sum(non_space[-2:]) / 2.0
        if end_avg > start_avg + 3.5:
            return "RISING"

    return "FALLING"

def calculate_rhythm(text, weights):
    wave = []
    for char in text.lower():
        if char in weights:
            wave.append(round(weights[char], 2))
        elif char.isalpha():
            weights[char] = 8.0
            wave.append(8.0)
    total_energy = round(sum(wave), 2)
    return wave, total_energy

def get_wave_contour(text, weights, bins=5):
    words = clean_text(text).split()
    if not words:
        return [0.0] * bins

    word_energies = [calculate_rhythm(w, weights)[1] for w in words]
    if len(word_energies) == 1:
        non_space = [weights.get(c, 8.0) for c in words[0]]
        series = non_space if non_space else [1.0]
    else:
        series = word_energies

    max_val = max(series) if max(series) > 0 else 1.0
    norm = [v / max_val for v in series]

    contour = []
    for b in range(bins):
        idx = min(int((b / bins) * len(norm)), len(norm) - 1)
        contour.append(round(norm[idx], 3))
    return contour

def compare_wave_shapes(shape_a, shape_b):
    if not shape_a or not shape_b or len(shape_a) != len(shape_b):
        return 1.0
    return sum(abs(a - b) for a, b in zip(shape_a, shape_b)) / len(shape_a)

def absorb_grammar(raw_text, brain, add_to_reply_bank=False):
    clean = clean_text(raw_text)
    if not clean:
        return
    wave, _ = calculate_rhythm(clean, brain["weights"])
    direction = detect_direction(raw_text, clean, wave)
    polarity = detect_polarity(clean)
    brain["phrase_modes"][clean] = direction
    brain["phrase_polarities"][clean] = polarity

    if add_to_reply_bank and is_complete_thought(clean):
        if clean not in brain["reply_bank"]:
            brain["reply_bank"].append(clean)

    words = clean.split()
    if words[0] not in WEAK_OR_INCOMPLETE and (len(words) >= 2 or words[0] in VALID_SINGLE_REPLIES):
        if words[0] not in brain["word_starters"]:
            brain["word_starters"].append(words[0])

    if words[-1] not in WEAK_OR_INCOMPLETE:
        if words[-1] not in brain["word_enders"]:
            brain["word_enders"].append(words[-1])

    for w in words:
        if w not in brain["real_words"]:
            brain["real_words"].append(w)

    for i in range(len(words) - 1):
        curr_w = words[i]
        next_w = words[i + 1]
        brain["word_transitions"].setdefault(curr_w, {})
        brain["word_transitions"][curr_w][next_w] = brain["word_transitions"][curr_w].get(next_w, 0) + 1

        if i < len(words) - 2:
            bi_key = f"{words[i]} {words[i+1]}"
            third_w = words[i + 2]
            brain["word_transitions"].setdefault(bi_key, {})
            brain["word_transitions"][bi_key][third_w] = brain["word_transitions"][bi_key].get(third_w, 0) + 1

def learn_pair(raw_prompt, raw_reply, brain):
    p_clean = clean_text(raw_prompt)
    r_clean = clean_text(raw_reply)
    if not p_clean or not r_clean:
        return
    absorb_grammar(raw_prompt, brain, add_to_reply_bank=False)
    absorb_grammar(raw_reply, brain, add_to_reply_bank=True)
    brain["pair_links"].setdefault(p_clean, [])
    if r_clean not in brain["pair_links"][p_clean]:
        brain["pair_links"][p_clean].append(r_clean)

def synthesize_complete_wave(target_energy, target_shape, desired_direction, in_polarity, seed_words, brain):
    weights = brain["weights"]
    word_trans = brain["word_transitions"]
    starters = [w for w in brain["word_starters"] if w not in WEAK_OR_INCOMPLETE] or brain["real_words"]
    enders = set(brain["word_enders"])
    if not starters:
        return ""

    if desired_direction == "FALLING":
        valid_starters = [w for w in starters if w not in QUESTION_STARTERS] or starters
    else:
        valid_starters = [w for w in starters if w in QUESTION_STARTERS] or starters

    # Enforce higher energy floor when polarity is emotional so replies carry real substance
    effective_target = max(68.0 if abs(in_polarity) >= 0.3 else 45.0, target_energy)
    min_words = 3 if abs(in_polarity) >= 0.3 else (2 if target_energy < 55.0 else 3)

    scored_starters = []
    for w in valid_starters:
        _, w_e = calculate_rhythm(w, weights)
        overlap_pen = 8.0 if w in seed_words else 0.0
        pol_pen = 0.0
        if in_polarity < -0.2:
            if w in POS_WORDS or w in GREETING_WORDS:
                pol_pen = 35.0
            elif w in EMPATHY_WORDS:
                pol_pen = -12.0
        scored_starters.append((abs(w_e - (effective_target * 0.25 + 6.0)) + overlap_pen + pol_pen, w))
    scored_starters.sort(key=lambda x: x[0])

    for _, start_word in scored_starters[:6]:
        chosen = [start_word]
        _, current_energy = calculate_rhythm(start_word, weights)
        current_word = start_word

        for _ in range(9):
            if len(chosen) >= min_words and current_energy >= effective_target - 4.0 and is_complete_thought(" ".join(chosen)):
                break

            remaining = effective_target - current_energy
            bi_key = f"{chosen[-2]} {chosen[-1]}" if len(chosen) >= 2 else ""
            next_map = word_trans.get(bi_key) or word_trans.get(current_word, {})
            if not next_map:
                break

            options = list(next_map.keys())
            scores = []
            for w in options:
                _, w_e = calculate_rhythm(w, weights)
                if len(chosen) >= min_words and current_energy + w_e > effective_target + 20.0:
                    scores.append(0.02)
                    continue
                rhythm_fit = 1.0 / (1.0 + abs(w_e - max(12.0, remaining)))
                grammar_freq = next_map[w]
                if len(chosen) + 1 < min_words and w in enders:
                    ender_bonus = 0.35
                elif len(chosen) + 1 >= min_words and w in enders and (current_energy + w_e) >= effective_target * 0.72:
                    ender_bonus = 2.8
                else:
                    ender_bonus = 1.0
                scores.append(rhythm_fit * grammar_freq * ender_bonus)

            next_word = random.choices(options, weights=scores, k=1)[0]
            _, nw_e = calculate_rhythm(next_word, weights)

            if len(chosen) >= min_words and current_energy + nw_e > effective_target + 22.0 and is_complete_thought(" ".join(chosen)):
                break

            chosen.append(next_word)
            current_energy += nw_e
            current_word = next_word

            if len(chosen) >= min_words and is_complete_thought(" ".join(chosen)) and current_energy >= effective_target * 0.78:
                break

        while len(chosen) > 1 and chosen[-1] in WEAK_OR_INCOMPLETE:
            chosen.pop()

        candidate = " ".join(chosen)
        if len(chosen) >= min_words and is_complete_thought(candidate):
            return candidate

    return ""

def get_rhythm_reply(raw_user_text, brain, prev_context=None):
    weights = brain["weights"]
    clean_in = clean_text(raw_user_text)
    input_wave, input_energy = calculate_rhythm(clean_in, weights)

    if not input_wave:
        return "say something first!", [], 0.0, "FALLING", 0.0, 0.0

    in_words_list = clean_in.split()
    in_words = set(in_words_list)
    is_short_input = len(in_words_list) <= 3

    in_direction = detect_direction(raw_user_text, clean_in, input_wave)
    in_shape = get_wave_contour(clean_in, weights)
    raw_polarity = detect_polarity(clean_in)

    # Multi-turn wave memory: carry 25% of previous turn's emotional polarity if current input is neutral
    if prev_context and abs(raw_polarity) < 0.15 and abs(prev_context.get("polarity", 0.0)) >= 0.3:
        in_polarity = round(prev_context["polarity"] * 0.45, 2)
    else:
        in_polarity = raw_polarity

    desired_direction = "FALLING" if in_direction == "RISING" else random.choice(["FALLING", "FALLING", "RISING"])

    last_beat = input_wave[-1]
    start_punchy = last_beat <= 4.0
    base_target = input_energy + 2.0 if start_punchy else max(18.0, input_energy - 2.0)

    # Energy Floor for Short Emotional Inputs: prevent answering "am sick" (43) with tiny neutral greetings
    if is_short_input and in_polarity < -0.2:
        target_energy = max(72.0, base_target + 28.0)
    elif is_short_input and in_polarity > 0.2:
        target_energy = max(55.0, base_target + 14.0)
    else:
        target_energy = base_target

    # 1. Exact paired links
    if clean_in in brain["pair_links"] and brain["pair_links"][clean_in]:
        linked = brain["pair_links"][clean_in]
        best_linked = min(
            linked,
            key=lambda p: abs(target_energy - calculate_rhythm(p, weights)[1])
        )
        r_wave, r_energy = calculate_rhythm(best_linked, weights)
        r_dir = brain["phrase_modes"].get(best_linked, detect_direction(best_linked, best_linked, r_wave))
        r_pol = brain["phrase_polarities"].get(best_linked, detect_polarity(best_linked))
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, get_wave_contour(best_linked, weights))) * 100, 1)
        return best_linked, r_wave, r_energy, r_dir, shape_sim, r_pol

    # 2. Short-Input Emotional Matching Subset Path (<= 3 words with emotional charge)
    candidate_pool = brain["reply_bank"]
    used_emotional_subset = False
    if is_short_input and abs(in_polarity) >= 0.25:
        if in_polarity < -0.25:
            emo_subset = [
                p for p in brain["reply_bank"]
                if is_complete_thought(p) and is_empathetic_reply(p) and calculate_rhythm(p, weights)[1] >= 55.0
            ]
        else:
            emo_subset = [
                p for p in brain["reply_bank"]
                if is_complete_thought(p) and detect_polarity(p) > 0.15 and not (set(p.split()) <= GREETING_WORDS)
            ]
        if emo_subset:
            candidate_pool = emo_subset
            used_emotional_subset = True

    scored = []
    for phrase in candidate_pool:
        if phrase == clean_in or not is_complete_thought(phrase):
            continue
        p_words_list = phrase.split()
        p_words = set(p_words_list)

        if is_short_input and p_words <= in_words:
            continue

        p_wave, p_energy = calculate_rhythm(phrase, weights)
        p_dir = brain["phrase_modes"].get(phrase, detect_direction(phrase, phrase, p_wave))
        p_pol = brain["phrase_polarities"].get(phrase, detect_polarity(phrase))
        p_shape = get_wave_contour(phrase, weights)

        energy_diff = abs(target_energy - p_energy)

        # In short emotional subset mode, prioritize emotional resonance & energy floor over raw letter-shape contour
        shape_weight = 6.0 if used_emotional_subset else (12.0 if is_short_input else 26.0)
        shape_diff = compare_wave_shapes(in_shape, p_shape) * shape_weight

        shared_content = (in_words & p_words) - {"you", "i", "im", "am", "are", "the", "a", "to", "it", "hey", "hi"}
        overlap_penalty = len(shared_content) * (2.5 if is_short_input else 4.5)

        # Strong Polarity Force: heavy penalty when emotional signs clash
        polarity_penalty = 0.0
        if in_polarity < -0.2:
            if p_pol > 0.1:
                polarity_penalty = 65.0  # Massive block against cheerful replies to negative states
            elif abs(p_pol) < 0.1 and not is_empathetic_reply(phrase):
                polarity_penalty = 38.0  # Strong push away from bland/neutral greetings ("hey man")
            elif is_empathetic_reply(phrase):
                polarity_penalty = -18.0  # Reward empathetic responses
        elif in_polarity > 0.2:
            if p_pol < -0.2:
                polarity_penalty = 55.0
            elif p_pol > 0.2:
                polarity_penalty = -10.0

        direction_penalty = 0.0 if p_dir == desired_direction else 14.0
        momentum_bonus = -3.0 if (start_punchy and p_wave and p_wave[0] >= 14.0) else 0.0

        total_score = (
            energy_diff + shape_diff + overlap_penalty +
            polarity_penalty + direction_penalty + momentum_bonus
        )
        scored.append((total_score, phrase, p_wave, p_energy, p_dir, p_shape, p_pol))

    scored.sort(key=lambda x: x[0])

    if scored and (used_emotional_subset or scored[0][0] <= 22.0) and random.random() < 0.85:
        top_k = scored[:min(3, len(scored))]
        _, reply, r_wave, r_energy, r_dir, r_shape, r_pol = random.choice(top_k)
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, r_shape)) * 100, 1)
        return reply, r_wave, r_energy, r_dir, shape_sim, r_pol

    # 3. Synthesize complete multi-word wave clause
    synth = synthesize_complete_wave(target_energy, in_shape, desired_direction, in_polarity, in_words, brain)
    if synth and synth != clean_in:
        r_wave, r_energy = calculate_rhythm(synth, weights)
        r_dir = detect_direction(synth, synth, r_wave)
        r_pol = detect_polarity(synth)
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, get_wave_contour(synth, weights))) * 100, 1)
        return synth, r_wave, r_energy, r_dir, shape_sim, r_pol

    if scored:
        _, reply, r_wave, r_energy, r_dir, r_shape, r_pol = scored[0]
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, r_shape)) * 100, 1)
        return reply, r_wave, r_energy, r_dir, shape_sim, r_pol

    return "...", [], 0.0, "FALLING", 0.0, 0.0

def train_fix(raw_user_text, raw_ideal_reply, brain, lr=0.45):
    learn_pair(raw_user_text, raw_ideal_reply, brain)

    weights = brain["weights"]
    in_wave, in_energy = calculate_rhythm(raw_user_text, weights)
    if not in_wave:
        return

    last_beat = in_wave[-1]
    target_energy = in_energy + 2.0 if last_beat <= 4.0 else max(18.0, in_energy - 2.0)

    clean_reply = "".join(c for c in raw_ideal_reply.lower() if c in weights and c != " ")
    if not clean_reply:
        return

    _, current_reply_energy = calculate_rhythm(clean_reply, weights)
    error = target_energy - current_reply_energy

    step = (error / len(clean_reply)) * lr
    for char in clean_reply:
        weights[char] = round(max(1.0, min(24.0, weights[char] + step)), 2)

def self_train(cycles, brain):
    if len(brain["reply_bank"]) < 2 or len(brain["real_words"]) < 4:
        print("  [System] Ingest a text file first so it has complete phrases to dream with.\n")
        return

    print(f"  [Self-Training] Running {cycles} strong-polarity rhythm cycles...")
    tuned_count = 0

    for _ in range(cycles):
        seed = random.choice(brain["reply_bank"])
        in_wave, in_energy = calculate_rhythm(seed, brain["weights"])
        if not in_wave:
            continue

        in_pol = brain["phrase_polarities"].get(seed, detect_polarity(seed))
        desired_dir = "FALLING"
        in_shape = get_wave_contour(seed, brain["weights"])

        start_punchy = in_wave[-1] <= 4.0
        target_energy = in_energy + 2.0 if start_punchy else max(18.0, in_energy - 2.0)

        candidate = synthesize_complete_wave(target_energy, in_shape, desired_dir, in_pol, set(seed.split()), brain)
        if not candidate or candidate == seed:
            continue

        _, c_energy = calculate_rhythm(candidate, brain["weights"])
        c_shape = get_wave_contour(candidate, brain["weights"])
        eff_target = max(68.0 if abs(in_pol) >= 0.3 else 45.0, target_energy)
        rhythm_error = abs(eff_target - c_energy)
        shape_error = compare_wave_shapes(in_shape, c_shape)

        if rhythm_error <= 12.0 and shape_error <= 0.40:
            weights = brain["weights"]
            clean_cand = "".join(c for c in candidate if c in weights and c != " ")
            if clean_cand:
                err = eff_target - c_energy
                step = (err / len(clean_cand)) * 0.12
                for char in clean_cand:
                    weights[char] = round(max(1.0, min(24.0, weights[char] + step)), 2)
                tuned_count += 1

        brain["self_play_cycles"] += 1

    save_brain(brain)
    print(f"  [Self-Training Complete] Total cycles: {brain['self_play_cycles']} | Harmonic updates: {tuned_count}\n")

def ingest_file(filepath, brain):
    if not os.path.exists(filepath):
        print(f"  [System] File not found: {filepath}\n")
        return
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = [line.strip() for line in f if clean_text(line)]

    for i, line in enumerate(raw_lines):
        if i % 2 == 0:
            absorb_grammar(line, brain, add_to_reply_bank=False)
        else:
            learn_pair(raw_lines[i - 1], line, brain)

    save_brain(brain)
    emo_count = sum(1 for p in brain["reply_bank"] if is_empathetic_reply(p))
    print(
        f"  [Ingested] {len(raw_lines)} lines | Verified replies: {len(brain['reply_bank'])} "
        f"(Empathetic: {emo_count}) | Bigram paths: {len(brain['word_transitions'])} | Pairs: {len(brain['pair_links'])}\n"
    )

def render_ascii_wave(wave, label):
    if not wave:
        return f"  {label}: (empty)"
    bars = []
    for v in wave[:24]:
        if v == 0:
            bars.append("_")
        elif v < 5:
            bars.append("▁")
        elif v < 9:
            bars.append("▄")
        elif v < 15:
            bars.append("▆")
        else:
            bars.append("█")
    return f"  {label}: {''.join(bars)}"

def run_benchmark(brain):
    samples = ["hi", "you good", "am sick", "am exhausted", "what are your plans for tonight?"]
    t0 = time.perf_counter()
    iters = 500
    for i in range(iters):
        get_rhythm_reply(samples[i % len(samples)], brain)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_reply_us = (elapsed_ms * 1000.0) / iters
    print(f"  [Speed Benchmark] {iters} wave-math replies generated in {elapsed_ms:.2f} ms ({per_reply_us:.1f} microseconds/reply)\n")

def run_chat():
    brain = load_brain()
    print("=== RHYTHM AI v8 (STRONG POLARITY FORCE + EMOTIONAL SUBSET + ENERGY FLOOR) ===")
    print("Commands:")
    print("  ingest <file.txt>   -> Absorb 10,000-word empathetic & conversational corpus")
    print("  dream <number>      -> Self-train weights on polarity-balanced waves")
    print("  fix <better reply>  -> Lock in a better reply & tune rhythm weights")
    print("  bench               -> Measure reply generation speed in microseconds")
    print("  weights             -> View learned letter weights")
    print("  quit                -> Save and exit\n")

    last_user_msg = None
    prev_context = None

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            save_brain(brain)
            print("Brain saved to rhythm_memory_v8.json. Goodbye!")
            break

        if user_input.lower() == "weights":
            print("  [Weights]:", brain["weights"], "\n")
            continue

        if user_input.lower() == "bench":
            run_benchmark(brain)
            continue

        if user_input.lower().startswith("dream"):
            parts = user_input.split()
            cycles = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 500
            self_train(cycles, brain)
            continue

        if user_input.lower().startswith("ingest "):
            path = user_input[7:].strip()
            ingest_file(path, brain)
            continue

        if user_input.lower().startswith("fix "):
            if not last_user_msg:
                print("  [System] Say something first before using 'fix'.\n")
                continue
            correction = user_input[4:].strip()
            train_fix(last_user_msg, correction, brain)
            save_brain(brain)
            _, new_energy = calculate_rhythm(correction, brain["weights"])
            print(f"  [Trained!] Linked '{last_user_msg}' -> '{correction}' (Energy: {new_energy}).\n")
            continue

        absorb_grammar(user_input, brain, add_to_reply_bank=False)
        save_brain(brain)
        last_user_msg = user_input

        in_wave, in_energy = calculate_rhythm(user_input, brain["weights"])
        in_dir = detect_direction(user_input, clean_text(user_input), in_wave)
        in_pol = detect_polarity(clean_text(user_input))
        reply, out_wave, out_energy, out_dir, shape_sim, out_pol = get_rhythm_reply(user_input, brain, prev_context)

        prev_context = {"energy": in_energy, "polarity": in_pol, "direction": in_dir}

        print(f"  [Your Rhythm]  Energy: {in_energy} | Dir: {in_dir} | Polarity: {in_pol:+} | Wave: {in_wave}")
        print(render_ascii_wave(in_wave, "Your Wave"))
        print(f"  [AI Rhythm]    Energy: {out_energy} | Dir: {out_dir} | Polarity: {out_pol:+} | Shape: {shape_sim}% | Wave: {out_wave}")
        print(render_ascii_wave(out_wave, "AI Wave  "))
        print(f"AI: {reply}\n")

if __name__ == "__main__":
    run_chat()
