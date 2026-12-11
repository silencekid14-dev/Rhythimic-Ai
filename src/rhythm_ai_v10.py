import json
import math
import os
import random
import time

MEMORY_FILE = "rhythm_memory_v10.json"

DEFAULT_WEIGHTS = {
    'h': 16.0, 'k': 16.0, 't': 16.0, 'y': 16.0, 'p': 16.0, 'b': 16.0, 'd': 16.0, 'g': 16.0,
    'l': 8.0,  'm': 8.0,  'n': 8.0,  's': 8.0,  'r': 8.0,  'v': 8.0,  'w': 8.0,  'z': 8.0,
    'f': 8.0,  'c': 8.0,
    'a': 4.0,  'e': 4.0,  'i': 2.0,  'o': 6.0,  'u': 2.0,
    'j': 12.0, 'q': 14.0, 'x': 12.0,
    ' ': 0.0
}

HARD_CONSONANTS = set("hktpbdgjqx")
VOWELS = set("aeiouy")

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
    "proud", "chill", "relaxing"
}

NEG_WORDS = {
    "sick", "tired", "sleepy", "sad", "bad", "hurt", "hurts", "sore", "stressed",
    "stress", "bored", "hungry", "starving", "hard", "hardest", "tricky", "bug",
    "stuck", "late", "sorry", "missed", "impossible", "problem", "worries", "no",
    "not", "never", "havent", "wont", "cant", "couldnt", "cold", "rain", "pain",
    "exhausted", "lonely", "anxious", "upset", "down", "rough", "awful", "terrible",
    "headache", "fever", "weak", "drained", "overwhelmed", "frustrated", "angry"
}

EMPATHY_WORDS = {
    "hope", "feel", "better", "soon", "rest", "easy", "care", "sorry", "hear",
    "here", "need", "anything", "drink", "water", "sleep", "relax", "breathe",
    "tough", "rough", "hang", "step", "break", "recharge", "mind", "talk"
}

GREETING_WORDS = {"hi", "hey", "yo", "hello", "sup", "morning", "night"}

# ------------------------------------------------------------------
# Brain
# ------------------------------------------------------------------

def load_brain():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            data.setdefault("self_play_cycles", 0)
            data.setdefault("contrastive_steps", 0)
            data.setdefault("reply_bank", [])
            data.setdefault("real_words", [])
            data.setdefault("word_transitions", {})
            data.setdefault("word_starters", [])
            data.setdefault("word_enders", [])
            data.setdefault("pair_links", {})
            data.setdefault("phrase_modes", {})
            data.setdefault("phrase_polarities", {})
            data.setdefault("raw_sentences", [])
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
        "raw_sentences": [],
        "self_play_cycles": 0,
        "contrastive_steps": 0
    }

def save_brain(brain):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(brain, f, indent=2)

def clean_text(text):
    return " ".join("".join(c for c in text.lower() if c.isalpha() or c == " ").split())

def normalize_weights(weights, target_mean=8.5):
    letters = [k for k in weights if k != " "]
    if not letters:
        return
    current_mean = sum(weights[k] for k in letters) / len(letters)
    if current_mean <= 0:
        return
    scale = target_mean / current_mean
    for k in letters:
        weights[k] = round(max(1.5, min(22.0, weights[k] * scale)), 3)

# ------------------------------------------------------------------
# Completeness + polarity (v8 core)
# ------------------------------------------------------------------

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
            if has_empathy and w in {"better", "well", "good", "okay", "fine"}:
                score -= 0.4
            else:
                score += 1.0

    if has_empathy and not any(w in {"awesome", "amazing", "great", "congrats", "fun", "excited"} for w in words):
        score -= 0.7

    return round(max(-1.0, min(1.0, score / max(1.0, len(words) * 0.45))), 2)

def is_empathetic_reply(clean_str):
    words = set(clean_str.split())
    if words <= GREETING_WORDS:
        return False
    if len(words & EMPATHY_WORDS) >= 1 and not (words & {"awesome", "amazing", "nice", "cool", "congrats", "fun"}):
        return True
    if len(words & NEG_WORDS) >= 1:
        return True
    return False

def detect_direction(raw_text, clean_str, wave=None):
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

    if wave and len([v for v in wave if v > 0]) >= 4:
        non_space = [v for v in wave if v > 0]
        start_avg = sum(non_space[:2]) / 2.0
        end_avg = sum(non_space[-2:]) / 2.0
        if end_avg > start_avg + 3.5:
            return "RISING"

    return "FALLING"

# ------------------------------------------------------------------
# 4-channel chord (v9 core)
# ------------------------------------------------------------------

def compute_chord(text, weights):
    clean = clean_text(text)
    if not clean:
        return [0.0, 0.0, 0.0, 0.0]

    beat = 0.0
    melody = 0.0
    phase = 0.0
    pol = 0.0

    words = clean.split()
    for w_idx, w in enumerate(words):
        if w in NEG_WORDS:
            pol -= 8.0
        elif w in POS_WORDS:
            pol += 6.0

        for c_idx, ch in enumerate(w):
            val = weights.get(ch, 8.0)
            if ch in HARD_CONSONANTS:
                beat += val
            elif ch in VOWELS:
                melody += val
            else:
                beat += val * 0.45
                melody += val * 0.45

            sign = 1.0 if ((c_idx + w_idx) % 2 == 0) else -0.75
            phase += val * sign * (1.0 + 0.15 * (c_idx % 4))

    return [
        round(beat, 2),
        round(melody, 2),
        round(phase, 2),
        round(max(-20.0, min(20.0, pol)), 2)
    ]

def chord_tension(chord_a, chord_b):
    beat_diff = abs(chord_a[0] - chord_b[0]) * 0.40
    melody_diff = abs(chord_a[1] - chord_b[1]) * 0.50
    phase_residual = abs(chord_a[2] + chord_b[2]) * 0.30   # opposite phase is good
    if chord_a[3] < -2.0 and chord_b[3] > 4.0:
        pol_tension = 55.0
    elif chord_a[3] > 2.0 and chord_b[3] < -3.0:
        pol_tension = 40.0
    else:
        pol_tension = abs(chord_a[3] - chord_b[3]) * 0.9

    return round(beat_diff + melody_diff + phase_residual + pol_tension, 3)

def calculate_rhythm(text, weights):
    """Legacy helper still used for energy floors and ASCII waves."""
    wave = []
    for char in text.lower():
        if char in weights:
            wave.append(round(weights[char], 2))
        elif char.isalpha():
            weights[char] = 8.0
            wave.append(8.0)
    total_energy = round(sum(wave), 2)
    return wave, total_energy

# ------------------------------------------------------------------
# Grammar absorption
# ------------------------------------------------------------------

def absorb_grammar(raw_text, brain, add_to_reply_bank=False):
    clean = clean_text(raw_text)
    if not clean:
        return

    wave, _ = calculate_rhythm(clean, brain["weights"])
    direction = detect_direction(raw_text, clean, wave)
    polarity = detect_polarity(clean)
    brain["phrase_modes"][clean] = direction
    brain["phrase_polarities"][clean] = polarity

    if clean not in brain["raw_sentences"]:
        brain["raw_sentences"].append(clean)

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

# ------------------------------------------------------------------
# Synthesis (improved with chord tension + completeness)
# ------------------------------------------------------------------

def synthesize_complete_wave(target_chord, desired_direction, in_polarity, seed_words, brain):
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

    min_words = 3 if abs(in_polarity) >= 0.25 else 2

    # Score starters by local chord distance + polarity safety
    scored_starts = []
    for w in valid_starters:
        w_chord = compute_chord(w, weights)
        dist = chord_tension(target_chord, w_chord) * 0.35
        if w in seed_words:
            dist += 10.0
        if in_polarity < -0.2 and w in POS_WORDS | GREETING_WORDS:
            dist += 30.0
        if in_polarity < -0.2 and w in EMPATHY_WORDS:
            dist -= 8.0
        scored_starts.append((dist, w))
    scored_starts.sort(key=lambda x: x[0])

    best_sentence = ""
    best_tension = 9999.0

    for _, start_w in scored_starts[:8]:
        chosen = [start_w]
        curr_text = start_w

        for _ in range(10):
            curr_chord = compute_chord(curr_text, weights)
            curr_t = chord_tension(target_chord, curr_chord)

            if (len(chosen) >= min_words
                and curr_t < 22.0
                and chosen[-1] in enders
                and chosen[-1] not in WEAK_OR_INCOMPLETE
                and is_complete_thought(curr_text)):
                break

            bi_key = f"{chosen[-2]} {chosen[-1]}" if len(chosen) >= 2 else ""
            next_map = word_trans.get(bi_key) or word_trans.get(chosen[-1], {})
            if not next_map:
                break

            candidates = []
            for next_w, freq in next_map.items():
                test_text = f"{curr_text} {next_w}"
                test_chord = compute_chord(test_text, weights)
                new_t = chord_tension(target_chord, test_chord)

                tension_drop = curr_t - new_t
                grammar_boost = math.log1p(freq) * 3.2
                ender_bonus = 5.0 if (len(chosen) >= 2 and next_w in enders and new_t < 30.0) else 0.0
                repeat_pen = 12.0 if next_w in chosen else 0.0
                pol_pen = 0.0
                if in_polarity < -0.2 and next_w in {"awesome", "great", "nice", "cool", "fun"}:
                    pol_pen = 25.0

                score = tension_drop + grammar_boost + ender_bonus - repeat_pen - pol_pen
                candidates.append((score, next_w, new_t))

            if not candidates:
                break

            candidates.sort(key=lambda x: x[0], reverse=True)
            top = candidates[:min(3, len(candidates))]
            pick_weights = [max(0.1, c[0] + 15.0) for c in top]
            picked = random.choices([c[1] for c in top], weights=pick_weights, k=1)[0]

            chosen.append(picked)
            curr_text = " ".join(chosen)

        # Clean trailing weak words
        while len(chosen) > 1 and chosen[-1] in WEAK_OR_INCOMPLETE:
            chosen.pop()

        final = " ".join(chosen)
        if len(chosen) >= min_words and is_complete_thought(final) and final != clean_text(" ".join(seed_words)):
            f_chord = compute_chord(final, weights)
            f_t = chord_tension(target_chord, f_chord)
            if f_t < best_tension:
                best_tension = f_t
                best_sentence = final

    return best_sentence

# ------------------------------------------------------------------
# Main reply engine (hybrid)
# ------------------------------------------------------------------

def get_rhythm_reply(raw_user_text, brain, prev_context=None):
    weights = brain["weights"]
    clean_in = clean_text(raw_user_text)
    input_wave, input_energy = calculate_rhythm(clean_in, weights)
    in_chord = compute_chord(clean_in, weights)

    if not input_wave:
        return "say something first!", [], 0.0, "FALLING", 0.0, 0.0, in_chord, [0,0,0,0]

    in_words_list = clean_in.split()
    in_words = set(in_words_list)
    is_short = len(in_words_list) <= 3

    in_direction = detect_direction(raw_user_text, clean_in, input_wave)
    raw_pol = detect_polarity(clean_in)

    if prev_context and abs(raw_pol) < 0.15 and abs(prev_context.get("polarity", 0.0)) >= 0.3:
        in_polarity = round(prev_context["polarity"] * 0.45, 2)
    else:
        in_polarity = raw_pol

    desired_direction = "FALLING" if in_direction == "RISING" else random.choice(["FALLING", "FALLING", "RISING"])

    # Target chord: slightly higher energy, opposite phase preference, polarity-aware
    desired_beat = max(22.0, in_chord[0] * 0.95)
    desired_melody = max(16.0, in_chord[1] * 0.95)
    desired_phase = -in_chord[2] * 0.80
    desired_pol = -7.0 if in_chord[3] < -2.0 else (5.0 if in_chord[3] > 2.0 else 0.0)
    target_chord = [desired_beat, desired_melody, desired_phase, desired_pol]

    # Energy floor for emotional short inputs
    if is_short and in_polarity < -0.2:
        target_chord[0] = max(target_chord[0], 55.0)
        target_chord[1] = max(target_chord[1], 28.0)
    elif is_short and in_polarity > 0.2:
        target_chord[0] = max(target_chord[0], 40.0)

    # 1. Exact pair links
    if clean_in in brain["pair_links"] and brain["pair_links"][clean_in]:
        linked = brain["pair_links"][clean_in]
        best = min(linked, key=lambda p: chord_tension(target_chord, compute_chord(p, weights)))
        r_wave, r_energy = calculate_rhythm(best, weights)
        r_chord = compute_chord(best, weights)
        r_dir = brain["phrase_modes"].get(best, detect_direction(best, best, r_wave))
        r_pol = brain["phrase_polarities"].get(best, detect_polarity(best))
        shape_sim = round(max(0.0, 100.0 - chord_tension(in_chord, r_chord) * 2.5), 1)
        return best, r_wave, r_energy, r_dir, shape_sim, r_pol, in_chord, r_chord

    # 2. Emotional subset for short charged inputs
    candidate_pool = brain["reply_bank"]
    used_emo = False
    if is_short and abs(in_polarity) >= 0.25:
        if in_polarity < -0.25:
            emo = [p for p in brain["reply_bank"]
                   if is_complete_thought(p) and is_empathetic_reply(p)
                   and calculate_rhythm(p, weights)[1] >= 50.0]
        else:
            emo = [p for p in brain["reply_bank"]
                   if is_complete_thought(p) and detect_polarity(p) > 0.15
                   and not (set(p.split()) <= GREETING_WORDS)]
        if emo:
            candidate_pool = emo
            used_emo = True

    # 3. Score reply bank with chord tension + polarity force
    scored = []
    for phrase in candidate_pool:
        if phrase == clean_in or not is_complete_thought(phrase):
            continue
        p_words = set(phrase.split())
        if is_short and p_words <= in_words:
            continue

        p_wave, p_energy = calculate_rhythm(phrase, weights)
        p_chord = compute_chord(phrase, weights)
        p_dir = brain["phrase_modes"].get(phrase, detect_direction(phrase, phrase, p_wave))
        p_pol = brain["phrase_polarities"].get(phrase, detect_polarity(phrase))

        tension = chord_tension(target_chord, p_chord)

        # Strong polarity force
        pol_pen = 0.0
        if in_polarity < -0.2:
            if p_pol > 0.15:
                pol_pen = 70.0
            elif abs(p_pol) < 0.12 and not is_empathetic_reply(phrase):
                pol_pen = 40.0
            elif is_empathetic_reply(phrase):
                pol_pen = -20.0
        elif in_polarity > 0.2:
            if p_pol < -0.2:
                pol_pen = 55.0
            elif p_pol > 0.2:
                pol_pen = -12.0

        dir_pen = 0.0 if p_dir == desired_direction else 12.0
        overlap = len((in_words & p_words) - {"you", "i", "im", "am", "are", "the", "a", "to", "it", "hey", "hi"})
        overlap_pen = overlap * (2.2 if is_short else 4.0)

        total = tension + pol_pen + dir_pen + overlap_pen
        scored.append((total, phrase, p_wave, p_energy, p_dir, p_pol, p_chord))

    scored.sort(key=lambda x: x[0])

    if scored and (used_emo or scored[0][0] <= 28.0) and random.random() < 0.82:
        top = scored[:min(3, len(scored))]
        _, reply, r_wave, r_energy, r_dir, r_pol, r_chord = random.choice(top)
        shape_sim = round(max(0.0, 100.0 - chord_tension(in_chord, r_chord) * 2.5), 1)
        return reply, r_wave, r_energy, r_dir, shape_sim, r_pol, in_chord, r_chord

    # 4. Generate
    synth = synthesize_complete_wave(target_chord, desired_direction, in_polarity, in_words, brain)
    if synth and synth != clean_in and is_complete_thought(synth):
        r_wave, r_energy = calculate_rhythm(synth, weights)
        r_chord = compute_chord(synth, weights)
        r_dir = detect_direction(synth, synth, r_wave)
        r_pol = detect_polarity(synth)
        shape_sim = round(max(0.0, 100.0 - chord_tension(in_chord, r_chord) * 2.5), 1)
        return synth, r_wave, r_energy, r_dir, shape_sim, r_pol, in_chord, r_chord

    if scored:
        _, reply, r_wave, r_energy, r_dir, r_pol, r_chord = scored[0]
        shape_sim = round(max(0.0, 100.0 - chord_tension(in_chord, r_chord) * 2.5), 1)
        return reply, r_wave, r_energy, r_dir, shape_sim, r_pol, in_chord, r_chord

    return "...", [], 0.0, "FALLING", 0.0, 0.0, in_chord, [0,0,0,0]

# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

def train_fix(raw_user, raw_ideal, brain, lr=0.40):
    learn_pair(raw_user, raw_ideal, brain)
    weights = brain["weights"]
    in_chord = compute_chord(raw_user, weights)
    ideal_chord = compute_chord(raw_ideal, weights)
    error = chord_tension(in_chord, ideal_chord)

    clean_reply = "".join(c for c in raw_ideal.lower() if c in weights and c != " ")
    if not clean_reply:
        return
    step = (error / max(1, len(clean_reply))) * lr * 0.15
    for ch in clean_reply:
        weights[ch] = round(max(1.5, min(22.0, weights[ch] + step)), 3)
    normalize_weights(weights)

def contrastive_wave_train(cycles, brain):
    sents = brain["raw_sentences"]
    if len(sents) < 6:
        print("  [System] Ingest more text first (need at least ~6 sentences).\n")
        return

    print(f"  [Contrastive Training] Running {cycles} wave-resonance cycles...")
    weights = brain["weights"]
    lr = 0.035
    improved = 0

    for step in range(cycles):
        idx = random.randint(0, len(sents) - 2)
        a = sents[idx]
        real_b = sents[idx + 1]
        fake_c = sents[random.randint(0, len(sents) - 1)]
        if fake_c == real_b:
            continue

        ca = compute_chord(a, weights)
        cb = compute_chord(real_b, weights)
        cc = compute_chord(fake_c, weights)

        t_real = chord_tension(ca, cb)
        t_fake = chord_tension(ca, cc)

        if t_real + 8.0 >= t_fake:
            # Push real closer, fake farther
            sign_b = 1.0 if (ca[0] + ca[1]) > (cb[0] + cb[1]) else -1.0
            for ch in real_b:
                if ch in weights and ch != " ":
                    weights[ch] += lr * sign_b
            sign_c = -1.0 if (ca[0] + ca[1]) > (cc[0] + cc[1]) else 1.0
            for ch in fake_c:
                if ch in weights and ch != " ":
                    weights[ch] += lr * sign_c * 0.65
            improved += 1

        if step % 40 == 0:
            normalize_weights(weights)
        brain["contrastive_steps"] += 1

    normalize_weights(weights)
    save_brain(brain)
    print(f"  [Training Complete] Steps: {brain['contrastive_steps']} | Adjustments: {improved} | Mean locked ~8.5\n")

def self_train(cycles, brain):
    if len(brain["reply_bank"]) < 3:
        print("  [System] Ingest a corpus first so the reply bank has material.\n")
        return

    print(f"  [Self-Training] Running {cycles} hybrid rhythm cycles...")
    tuned = 0
    for _ in range(cycles):
        seed = random.choice(brain["reply_bank"])
        in_chord = compute_chord(seed, brain["weights"])
        in_pol = brain["phrase_polarities"].get(seed, detect_polarity(seed))
        target = [
            max(30.0, in_chord[0] * 0.95),
            max(18.0, in_chord[1] * 0.95),
            -in_chord[2] * 0.8,
            -6.0 if in_chord[3] < -2 else (4.0 if in_chord[3] > 2 else 0.0)
        ]
        cand = synthesize_complete_wave(target, "FALLING", in_pol, set(seed.split()), brain)
        if not cand or cand == seed or not is_complete_thought(cand):
            continue
        c_chord = compute_chord(cand, brain["weights"])
        if chord_tension(target, c_chord) < 20.0:
            # small weight nudge
            weights = brain["weights"]
            for ch in cand:
                if ch in weights and ch != " ":
                    weights[ch] = round(max(1.5, min(22.0, weights[ch] + 0.08)), 3)
            tuned += 1
        brain["self_play_cycles"] += 1

    normalize_weights(brain["weights"])
    save_brain(brain)
    print(f"  [Self-Training Complete] Cycles: {brain['self_play_cycles']} | Updates: {tuned}\n")

# ------------------------------------------------------------------
# Ingest + utilities
# ------------------------------------------------------------------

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

    # Also absorb every line as raw sentence for contrastive training
    for line in raw_lines:
        absorb_grammar(line, brain, add_to_reply_bank=False)

    save_brain(brain)
    emo = sum(1 for p in brain["reply_bank"] if is_empathetic_reply(p))
    print(
        f"  [Ingested] {len(raw_lines)} lines | Verified replies: {len(brain['reply_bank'])} "
        f"(Empathetic: {emo}) | Bigrams: {len(brain['word_transitions'])} | "
        f"Pairs: {len(brain['pair_links'])} | Raw sentences: {len(brain['raw_sentences'])}\n"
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
    samples = ["hi", "you okay", "am sick", "nothing new", "how does the chord system work"]
    t0 = time.perf_counter()
    iters = 400
    for i in range(iters):
        get_rhythm_reply(samples[i % len(samples)], brain)
    elapsed = (time.perf_counter() - t0) * 1000.0
    print(f"  [Speed] {iters} replies in {elapsed:.1f} ms  ({(elapsed*1000)/iters:.1f} µs/reply)\n")

# ------------------------------------------------------------------
# Main loop
# ------------------------------------------------------------------

def run_chat():
    brain = load_brain()
    print("=== RHYTHM AI v10 (v8 reliability + v9 4-channel chord) ===")
    print("Commands:")
    print("  ingest <file.txt>   -> Absorb dialogue / any text")
    print("  dream <n>           -> Classic self-play on reply bank")
    print("  train <n>           -> Contrastive chord training (v9 style)")
    print("  fix <better reply>  -> Lock a better answer + tune weights")
    print("  bench               -> Speed test")
    print("  weights             -> Show letter weights")
    print("  quit                -> Save & exit\n")

    last_user = None
    prev_ctx = None

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            save_brain(brain)
            print("Brain saved to rhythm_memory_v10.json. Bye!")
            break

        if user_input.lower() == "weights":
            print("  [Weights]:", brain["weights"], "\n")
            continue

        if user_input.lower() == "bench":
            run_benchmark(brain)
            continue

        if user_input.lower().startswith("dream"):
            parts = user_input.split()
            n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1000
            self_train(n, brain)
            continue

        if user_input.lower().startswith("train"):
            parts = user_input.split()
            n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 3000
            contrastive_wave_train(n, brain)
            continue

        if user_input.lower().startswith("ingest "):
            path = user_input[7:].strip()
            ingest_file(path, brain)
            continue

        if user_input.lower().startswith("fix "):
            if not last_user:
                print("  [System] Talk first, then use fix.\n")
                continue
            correction = user_input[4:].strip()
            train_fix(last_user, correction, brain)
            save_brain(brain)
            print(f"  [Trained] '{last_user}' → '{correction}'\n")
            continue

        # Normal chat
        absorb_grammar(user_input, brain, add_to_reply_bank=False)
        save_brain(brain)
        last_user = user_input

        reply, out_wave, out_energy, out_dir, shape_sim, out_pol, in_chord, out_chord = \
            get_rhythm_reply(user_input, brain, prev_ctx)

        in_wave, in_energy = calculate_rhythm(user_input, brain["weights"])
        in_dir = detect_direction(user_input, clean_text(user_input), in_wave)
        in_pol = detect_polarity(clean_text(user_input))

        prev_ctx = {"energy": in_energy, "polarity": in_pol, "direction": in_dir}

        print(f"  [Your Chord]  Beat:{in_chord[0]:.1f}  Mel:{in_chord[1]:.1f}  Phase:{in_chord[2]:+.1f}  Pol:{in_chord[3]:+.1f}")
        print(f"  [AI   Chord]  Beat:{out_chord[0]:.1f}  Mel:{out_chord[1]:.1f}  Phase:{out_chord[2]:+.1f}  Pol:{out_chord[3]:+.1f}  | Shape:{shape_sim}%")
        print(render_ascii_wave(in_wave, "Your Wave"))
        print(render_ascii_wave(out_wave, "AI Wave  "))
        print(f"AI: {reply}\n")

if __name__ == "__main__":
    run_chat()