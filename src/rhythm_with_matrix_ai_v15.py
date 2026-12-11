"""
RHYTHM AI v15 (CUSTOM MATRIX + PHYSICS)
=======================================
No numpy. No external libraries. Just pure Python math.

Added:
  - PurePythonMatrix: Sparse word-word co-occurrence matrix.
  - Cosine Similarity computed manually via dicts.
  - 'why' command updated to show Matrix score alongside Physics score.
"""

import json
import math
import os
import random
import time

MEMORY_FILE = "rhythm_memory_v15.json"

DEFAULT_WEIGHTS = {
    'h': 16.0, 'k': 16.0, 't': 16.0, 'y': 16.0, 'p': 16.0, 'b': 16.0, 'd': 16.0, 'g': 16.0,
    'l': 8.0,  'm': 8.0,  'n': 8.0,  's': 8.0,  'r': 8.0,  'v': 8.0,  'w': 8.0,  'z': 8.0,
    'f': 8.0,  'c': 8.0,
    'a': 4.0,  'e': 4.0,  'i': 2.0,  'o': 6.0,  'u': 2.0,
    'j': 12.0, 'q': 14.0, 'x': 12.0,
    ' ': 0.0
}

FREQ_HARD   = 3.2
FREQ_SOFT   = 1.6
FREQ_VOWEL  = 0.7

HARD_CONSONANTS = set("hktpbdgjqx")
SOFT_CONSONANTS = set("lmnsrvwzf c")
VOWELS          = set("aeiouy")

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

CONVERSATIONAL_POS = {
    "glad", "good", "great", "nice", "awesome", "happy", "cool", "well", "fine", "sure"
}

ACKNOWLEDGMENTS = {
    "glad to hear it", "nice", "that sounds great", "awesome", "cool", 
    "good to know", "alright", "sounds good", "happy for you"
}

GREETING_WORDS = {"hi", "hey", "yo", "hello", "sup", "morning", "night"}

# Global debug storage
last_debug_scored = []
last_debug_input = ""
last_debug_target = []

# ---------------------------------------------------------------------
# CUSTOM MATRIX (No numpy)
# ---------------------------------------------------------------------
class PurePythonMatrix:
    def __init__(self):
        self.matrix = {}
        
    def build(self, sentences):
        self.matrix = {}
        for s in sentences:
            words = s.split()
            for i, w1 in enumerate(words):
                if w1 not in self.matrix:
                    self.matrix[w1] = {}
                for j in range(max(0, i - 2), min(len(words), i + 3)):
                    if i != j:
                        w2 = words[j]
                        self.matrix[w1][w2] = self.matrix[w1].get(w2, 0) + 1
                            
    def get_vector(self, text):
        vec = {}
        words = text.split()
        for w in words:
            if w in self.matrix:
                for neighbor, count in self.matrix[w].items():
                    vec[neighbor] = vec.get(neighbor, 0) + count
        for w in words:
            vec[w] = vec.get(w, 0) + 1
        return vec
        
    def similarity(self, text_a, text_b):
        va = self.get_vector(text_a)
        vb = self.get_vector(text_b)
        
        if not va or not vb:
            return 0.0
            
        dot = 0.0
        for k in va:
            if k in vb:
                dot += va[k] * vb[k]
                
        if dot == 0.0:
            return 0.0
            
        norm_a = math.sqrt(sum(v * v for v in va.values()))
        norm_b = math.sqrt(sum(v * v for v in vb.values()))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
            
        return dot / (norm_a * norm_b)

matrix_engine = PurePythonMatrix()

# ---------------------------------------------------------------------
# Brain I/O
# ---------------------------------------------------------------------

def load_brain():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}

    data.setdefault("weights", DEFAULT_WEIGHTS.copy())
    data.setdefault("reply_bank", [])
    data.setdefault("real_words", [])
    data.setdefault("word_transitions", {})
    data.setdefault("word_starters", [])
    data.setdefault("word_enders", [])
    data.setdefault("pair_links", {})
    data.setdefault("phrase_modes", {})
    data.setdefault("phrase_polarities", {})
    data.setdefault("raw_sentences", [])
    data.setdefault("self_play_cycles", 0)
    data.setdefault("contrastive_steps", 0)

    normalize_weights(data["weights"], target_mean=8.5, soft=True)
    matrix_engine.build(data["raw_sentences"])
    
    return data

def save_brain(brain):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(brain, f, indent=2)

def clean_text(text):
    return " ".join("".join(c for c in text.lower() if c.isalpha() or c == " ").split())

def normalize_weights(weights, target_mean=8.5, soft=False):
    letters = [k for k in weights if k != " "]
    if not letters:
        return
    current = sum(weights[k] for k in letters) / len(letters)
    if current <= 0:
        return
    scale = target_mean / current
    for k in letters:
        new_val = weights[k] * scale
        if soft:
            new_val = 0.65 * new_val + 0.35 * target_mean
        weights[k] = round(max(1.8, min(20.0, new_val)), 3)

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
    has_empathy = any(w in EMPATHY_WORDS for w in words)

    for i, w in enumerate(words):
        is_negated = i > 0 and words[i-1] in {"not", "never", "dont", "cant", "wont"}
        if w in NEG_WORDS:
            if is_negated: score += 1.0  
            else: score -= 1.2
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

def letter_freq(ch):
    if ch in HARD_CONSONANTS:
        return FREQ_HARD
    if ch in VOWELS:
        return FREQ_VOWEL
    return FREQ_SOFT

def compute_physical_state(text, weights):
    clean = clean_text(text)
    if not clean:
        return [0.0, 0.0, 0.0, 0.0, 0.0], []

    kinetic = 0.0
    potential = 0.0
    phase = 0.0
    polarity_force = 0.0
    wave = []
    last_amp = 0.0

    words = clean.split()
    for w_idx, w in enumerate(words):
        if w in NEG_WORDS:
            polarity_force -= 9.0
        elif w in POS_WORDS:
            polarity_force += 6.5

        for c_idx, ch in enumerate(w):
            amp = weights.get(ch, 8.0)
            freq = letter_freq(ch)
            phase += freq * (1.0 + 0.12 * c_idx)
            kinetic += amp * freq * 0.55
            potential += (amp * amp) * 0.018
            wave.append(round(amp, 2))
            last_amp = amp

        phase += 0.8

    char_count = len(clean.replace(" ", ""))
    if char_count > 0:
        kinetic = kinetic / char_count
        potential = potential / char_count

    polarity_force = max(-22.0, min(22.0, polarity_force))
    return [
        round(kinetic, 2),
        round(potential, 2),
        round(phase, 2),
        round(polarity_force, 2),
        round(last_amp, 2)
    ], wave

def residual_action(state_a, state_b):
    ke_diff = abs(state_a[0] - state_b[0]) * 6.0
    pe_diff = abs(state_a[1] - state_b[1]) * 8.0
    
    dphase = state_a[2] - state_b[2]
    interference = (1.0 - math.cos(dphase * 0.15)) * 12.0
    
    if state_a[3] < -3.0 and state_b[3] > 5.0:
        pol_cost = 60.0
    elif state_a[3] > 3.0 and state_b[3] < -4.0:
        pol_cost = 45.0
    else:
        pol_cost = abs(state_a[3] - state_b[3]) * 0.95

    mom_cost = 0.0
    if state_a[4] <= 5.0 and state_b[4] < 10.0:
        mom_cost = 8.0   
    elif state_a[4] <= 5.0 and state_b[4] >= 14.0:
        mom_cost = -6.0  

    return round(ke_diff + pe_diff + interference + pol_cost + mom_cost, 3)

def calculate_rhythm(text, weights):
    wave = []
    for char in text.lower():
        if char in weights:
            wave.append(round(weights[char], 2))
        elif char.isalpha():
            weights[char] = 8.0
            wave.append(8.0)
    return wave, round(sum(wave), 2)

def absorb_grammar(raw_text, brain, add_to_reply_bank=False):
    clean = clean_text(raw_text)
    if not clean:
        return

    state, wave = compute_physical_state(clean, brain["weights"])
    direction = detect_direction(raw_text, clean, wave)
    polarity = detect_polarity(clean)
    brain["phrase_modes"][clean] = direction
    brain["phrase_polarities"][clean] = polarity

    if clean not in brain["raw_sentences"]:
        brain["raw_sentences"].append(clean)

    if add_to_reply_bank and is_complete_thought(clean):
        if clean not in brain["reply_bank"]:
            brain["reply_bank"].append(clean)
            if len(clean.split()) <= 3 and polarity > 0.2:
                brain["reply_bank"].append("glad to hear it")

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

def synthesize_by_action(target_state, desired_direction, in_polarity, seed_words, brain):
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

    scored_starts = []
    for w in valid_starters:
        w_state, _ = compute_physical_state(w, weights)
        act = residual_action(target_state, w_state) * 0.4
        if w in seed_words: act += 11.0
        if in_polarity < -0.2 and w in POS_WORDS | GREETING_WORDS: act += 28.0
        if in_polarity < -0.2 and w in EMPATHY_WORDS: act -= 9.0
        scored_starts.append((act, w))
    scored_starts.sort(key=lambda x: x[0])

    best_sentence = ""
    best_action = 9999.0

    for _, start_w in scored_starts[:7]:
        chosen = [start_w]
        curr_text = start_w

        for _ in range(11):
            curr_state, _ = compute_physical_state(curr_text, weights)
            curr_act = residual_action(target_state, curr_state)

            if (len(chosen) >= min_words and curr_act < 19.0 and chosen[-1] in enders 
                and chosen[-1] not in WEAK_OR_INCOMPLETE and is_complete_thought(curr_text)):
                break

            bi_key = f"{chosen[-2]} {chosen[-1]}" if len(chosen) >= 2 else ""
            next_map = word_trans.get(bi_key) or word_trans.get(chosen[-1], {})
            if not next_map: break

            candidates = []
            for next_w, freq in next_map.items():
                test_text = f"{curr_text} {next_w}"
                test_state, _ = compute_physical_state(test_text, weights)
                new_act = residual_action(target_state, test_state)

                action_drop = curr_act - new_act
                grammar_boost = math.log1p(freq) * 3.4
                ender_bonus = 5.5 if (len(chosen) >= 2 and next_w in enders and new_act < 28.0) else 0.0
                repeat_pen = 13.0 if next_w in chosen else 0.0
                pol_pen = 26.0 if (in_polarity < -0.2 and next_w in {"awesome", "great", "nice", "cool", "fun"}) else 0.0

                score = action_drop + grammar_boost + ender_bonus - repeat_pen - pol_pen
                candidates.append((score, next_w, new_act))

            if not candidates: break

            candidates.sort(key=lambda x: x[0], reverse=True)
            top = candidates[:min(3, len(candidates))]
            pick_weights = [max(0.1, c[0] + 16.0) for c in top]
            picked = random.choices([c[1] for c in top], weights=pick_weights, k=1)[0]

            chosen.append(picked)
            curr_text = " ".join(chosen)

        while len(chosen) > 1 and chosen[-1] in WEAK_OR_INCOMPLETE:
            chosen.pop()

        final = " ".join(chosen)
        if len(chosen) >= min_words and is_complete_thought(final) and final != clean_text(" ".join(seed_words)):
            f_state, _ = compute_physical_state(final, weights)
            f_act = residual_action(target_state, f_state)
            if f_act < best_action:
                best_action = f_act
                best_sentence = final

    return best_sentence

def get_rhythm_reply(raw_user_text, brain, prev_context=None):
    global last_debug_scored, last_debug_input, last_debug_target
    
    weights = brain["weights"]
    clean_in = clean_text(raw_user_text)
    in_state, in_wave = compute_physical_state(clean_in, weights)
    
    if not in_wave:
        return "say something first!", [], 0.0, "FALLING", 0.0, 0.0, in_state, [0,0,0,0,0]

    in_words_list = clean_in.split()
    in_words = set(in_words_list)
    is_short = len(in_words_list) <= 3

    in_direction = detect_direction(raw_user_text, clean_in, in_wave)
    raw_pol = detect_polarity(clean_in)

    if prev_context and abs(raw_pol) < 0.15 and abs(prev_context.get("polarity", 0.0)) >= 0.3:
        in_polarity = round(prev_context["polarity"] * 0.45, 2)
    else:
        in_polarity = raw_pol

    desired_direction = "FALLING" if in_direction == "RISING" else random.choice(["FALLING", "FALLING", "RISING"])

    target_state = [
        max(4.5, in_state[0] * 0.95),
        max(2.0, in_state[1] * 0.95),
        -in_state[2] * 0.75,
        -8.0 if in_state[3] < -2.5 else (5.5 if in_state[3] > 2.5 else 0.0),
        15.0 if in_state[4] <= 5.0 else in_state[4]  
    ]

    if is_short and in_polarity < -0.2:
        target_state[0] = max(target_state[0], 5.5)
        target_state[1] = max(target_state[1], 2.5)
    elif is_short and in_polarity > 0.2:
        target_state[0] = max(target_state[0], 4.5)

    last_debug_input = raw_user_text
    last_debug_target = target_state
    
    # 1. Exact pair links
    if clean_in in brain["pair_links"] and brain["pair_links"][clean_in]:
        linked = brain["pair_links"][clean_in]
        best = min(linked, key=lambda p: residual_action(target_state, compute_physical_state(p, weights)[0]))
        r_state, r_wave = compute_physical_state(best, weights)
        r_dir = brain["phrase_modes"].get(best, detect_direction(best, best, r_wave))
        r_pol = brain["phrase_polarities"].get(best, detect_polarity(best))
        shape_sim = round(max(0.0, 100.0 - residual_action(in_state, r_state) * 1.5), 1)
        last_debug_scored = [(0, best, r_wave, sum(r_wave), r_dir, r_pol, r_state, "Exact Pair Link")]
        return best, r_wave, sum(r_wave), r_dir, shape_sim, r_pol, in_state, r_state

    candidate_pool = brain["reply_bank"]
    used_emo = False
    if is_short and abs(in_polarity) >= 0.25:
        if in_polarity < -0.25:
            emo = [p for p in brain["reply_bank"] if is_complete_thought(p) and is_empathetic_reply(p)]
        else:
            emo = [p for p in brain["reply_bank"] if is_complete_thought(p) and detect_polarity(p) > 0.15 and not (set(p.split()) <= GREETING_WORDS)]
        if emo:
            candidate_pool = emo
            used_emo = True

    scored = []
    for phrase in candidate_pool:
        if phrase == clean_in or not is_complete_thought(phrase):
            continue
        p_words = set(phrase.split())
        if is_short and p_words <= in_words:
            continue

        p_state, p_wave = compute_physical_state(phrase, weights)
        p_dir = brain["phrase_modes"].get(phrase, detect_direction(phrase, phrase, p_wave))
        p_pol = brain["phrase_polarities"].get(phrase, detect_polarity(phrase))

        # --- PHYSICS ENGINE ---
        action = residual_action(target_state, p_state)

        pol_pen = 0.0
        if in_polarity < -0.2:
            if p_pol > 0.15: pol_pen = 68.0
            elif abs(p_pol) < 0.12 and not is_empathetic_reply(phrase): pol_pen = 38.0
            elif is_empathetic_reply(phrase): pol_pen = -18.0
        elif in_polarity > 0.2:
            if p_pol < -0.2: pol_pen = 52.0
            elif p_pol > 0.2: pol_pen = -11.0

        semantic_pen = 0.0
        if is_short and in_polarity > 0.2:
            if not any(w in p_words for w in CONVERSATIONAL_POS): semantic_pen = 55.0

        if is_short and len(in_words_list) <= 2 and clean_in not in QUESTION_STARTERS:
            if phrase in ACKNOWLEDGMENTS: semantic_pen -= 40.0
            elif any(w in p_words for w in {"sleep", "night", "bed", "autumn", "languages"}): semantic_pen += 80.0

        dir_pen = 0.0 if p_dir == desired_direction else 11.0
        overlap = len((in_words & p_words) - {"you", "i", "im", "am", "are", "the", "a", "to", "it", "hey", "hi"})
        overlap_pen = overlap * (2.3 if is_short else 4.2)

        # --- MATRIX ENGINE ---
        semantic_sim = matrix_engine.similarity(clean_in, phrase)
        matrix_bonus = semantic_sim * 35.0

        total = action + pol_pen + semantic_pen + dir_pen + overlap_pen - matrix_bonus
        scored.append((total, phrase, p_wave, sum(p_wave), p_dir, p_pol, p_state, f"Phys:{action:.1f} Mat:{semantic_sim:+.2f}"))

    scored.sort(key=lambda x: x[0])
    last_debug_scored = scored

    if scored and (used_emo or scored[0][0] <= 26.0) and random.random() < 0.84:
        top = scored[:min(3, len(scored))]
        _, reply, r_wave, r_energy, r_dir, r_pol, r_state, _ = random.choice(top)
        shape_sim = round(max(0.0, 100.0 - residual_action(in_state, r_state) * 1.5), 1)
        return reply, r_wave, r_energy, r_dir, shape_sim, r_pol, in_state, r_state

    synth = synthesize_by_action(target_state, desired_direction, in_polarity, in_words, brain)
    if synth and synth != clean_in and is_complete_thought(synth):
        r_state, r_wave = compute_physical_state(synth, weights)
        r_dir = detect_direction(synth, synth, r_wave)
        r_pol = detect_polarity(synth)
        shape_sim = round(max(0.0, 100.0 - residual_action(in_state, r_state) * 1.5), 1)
        last_debug_scored = [(0, synth, r_wave, sum(r_wave), r_dir, r_pol, r_state, "Synthesized")]
        return synth, r_wave, sum(r_wave), r_dir, shape_sim, r_pol, in_state, r_state

    if scored:
        _, reply, r_wave, r_energy, r_dir, r_pol, r_state, _ = scored[0]
        shape_sim = round(max(0.0, 100.0 - residual_action(in_state, r_state) * 1.5), 1)
        return reply, r_wave, r_energy, r_dir, shape_sim, r_pol, in_state, r_state

    return "...", [], 0.0, "FALLING", 0.0, 0.0, in_state, [0,0,0,0,0]

def train_fix(raw_user, raw_ideal, brain, lr=0.38):
    learn_pair(raw_user, raw_ideal, brain)
    weights = brain["weights"]
    in_state, _ = compute_physical_state(raw_user, weights)
    ideal_state, _ = compute_physical_state(raw_ideal, weights)
    error = residual_action(in_state, ideal_state)

    clean_reply = "".join(c for c in raw_ideal.lower() if c in weights and c != " ")
    if not clean_reply:
        return
    step = (error / max(1, len(clean_reply))) * lr * 0.13
    for ch in clean_reply:
        weights[ch] = round(max(1.8, min(20.0, weights[ch] + step)), 3)
    normalize_weights(weights, soft=True)

def contrastive_wave_train(cycles, brain, chat_mode=False):
    sents = brain["raw_sentences"]
    if len(sents) < 6:
        print("  [System] Ingest more text first.\n")
        return

    if chat_mode:
        print(f"  [Inference Debug Mode]")
        print("  Showing how the physics engine picks replies...\n")
    else:
        print(f"  [Contrastive Physics Training] Running {cycles} residual-action cycles...")

    weights = brain["weights"]
    lr = 0.028
    improved = 0

    for step in range(cycles):
        idx = random.randint(0, len(sents) - 2)
        a = sents[idx]
        real_b = sents[idx + 1]
        fake_c = sents[random.randint(0, len(sents) - 1)]
        if fake_c == real_b:
            continue

        sa, _ = compute_physical_state(a, weights)
        sb, _ = compute_physical_state(real_b, weights)
        sc, _ = compute_physical_state(fake_c, weights)

        t_real = residual_action(sa, sb)
        t_fake = residual_action(sa, sc)

        if t_real + 7.5 >= t_fake:
            sign_b = 1.0 if (sa[0] + sa[1]) > (sb[0] + sb[1]) else -1.0
            for ch in real_b:
                if ch in weights and ch != " ":
                    weights[ch] += lr * sign_b
            sign_c = -1.0 if (sa[0] + sa[1]) > (sc[0] + sc[1]) else 1.0
            for ch in fake_c:
                if ch in weights and ch != " ":
                    weights[ch] += lr * sign_c * 0.6
            improved += 1
            
            if chat_mode and step % 50 == 0:
                print(f"  [Step {step}]")
                print(f"    Context A: '{a}'")
                print(f"    Real B:    '{real_b}' (Tension: {t_real:.1f})")
                print(f"    Fake C:    '{fake_c}' (Tension: {t_fake:.1f})")
                print(f"    -> Adjusting weights.\n")

        if step % 45 == 0:
            normalize_weights(weights, soft=True)
        brain["contrastive_steps"] += 1

    normalize_weights(weights, soft=True)
    save_brain(brain)
    print(f"  [Training Complete] Steps: {brain['contrastive_steps']} | Adjustments: {improved}\n")

def self_train(cycles, brain):
    if len(brain["reply_bank"]) < 3:
        print("  [System] Ingest a corpus first.\n")
        return

    print(f"  [Self-Training] Running {cycles} physical action cycles...")
    tuned = 0
    for _ in range(cycles):
        seed = random.choice(brain["reply_bank"])
        in_state, _ = compute_physical_state(seed, brain["weights"])
        in_pol = brain["phrase_polarities"].get(seed, detect_polarity(seed))
        target = [
            max(32.0, in_state[0] * 0.95),
            max(14.0, in_state[1] * 0.95),
            -in_state[2] * 0.75,
            -7.0 if in_state[3] < -2.5 else (5.0 if in_state[3] > 2.5 else 0.0),
            15.0 if in_state[4] <= 5.0 else in_state[4]
        ]
        cand = synthesize_by_action(target, "FALLING", in_pol, set(seed.split()), brain)
        if not cand or cand == seed or not is_complete_thought(cand):
            continue
        c_state, _ = compute_physical_state(cand, brain["weights"])
        if residual_action(target, c_state) < 18.0:
            weights = brain["weights"]
            for ch in cand:
                if ch in weights and ch != " ":
                    weights[ch] = round(max(1.8, min(20.0, weights[ch] + 0.07)), 3)
            tuned += 1
        brain["self_play_cycles"] += 1

    normalize_weights(brain["weights"], soft=True)
    save_brain(brain)
    print(f"  [Self-Training Complete] Cycles: {brain['self_play_cycles']} | Updates: {tuned}\n")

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

    for line in raw_lines:
        absorb_grammar(line, brain, add_to_reply_bank=False)

    matrix_engine.build(brain["raw_sentences"])

    save_brain(brain)
    emo = sum(1 for p in brain["reply_bank"] if is_empathetic_reply(p))
    print(
        f"  [Ingested] {len(raw_lines)} lines | Verified replies: {len(brain['reply_bank'])} "
        f"(Empathetic: {emo}) | Bigrams: {len(brain['word_transitions'])} | "
        f"Matrix Vocab: {len(matrix_engine.matrix)}\n"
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
    samples = ["hi", "you okay", "am sick", "nothing new", "how does the physical wave work"]
    t0 = time.perf_counter()
    iters = 350
    for i in range(iters):
        get_rhythm_reply(samples[i % len(samples)], brain)
    elapsed = (time.perf_counter() - t0) * 1000.0
    print(f"  [Speed] {iters} replies in {elapsed:.1f} ms  ({(elapsed*1000)/iters:.1f} µs/reply)\n")

def run_chat():
    brain = load_brain()
    print("=== RHYTHM AI v15 (CUSTOM MATRIX + PHYSICS) ===")
    print("Zero dependencies. Pure Python Matrix + Physics.")
    print("Commands:")
    print("  ingest <file.txt>   -> Absorb dialogue / any text")
    print("  dream <n>           -> Self-play on reply bank")
    print("  train <n> [-c]      -> Contrastive training. Add -c for Debug.")
    print("  fix <better reply>  -> Lock a better answer + tune weights")
    print("  why                 -> Explain exactly why the AI chose its last reply")
    print("  bench               -> Speed test")
    print("  weights             -> Show letter weights")
    print("  quit                -> Save & exit\n")

    last_user = None
    prev_ctx = None
    chat_debug_mode = False

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            save_brain(brain)
            print("Brain saved to rhythm_memory_v15.json. Bye!")
            break

        if user_input.lower() == "why":
            if not last_debug_scored:
                print("  [System] Nothing to explain yet.\n")
                continue
            
            print(f"\n  [DEBUG: Why did you reply to '{last_debug_input}'?]")
            print("  " + "-"*85)
            print(f"  {'SCORE':<8} | {'PHYSICS & MATRIX':<25} | {'REPLY CANDIDATE':<35} | {'POLARITY'}")
            print("  " + "-"*85)
            
            for s in last_debug_scored[:8]:
                score, phrase, p_wave, p_energy, p_dir, p_pol, p_state, p_meta = s
                print(f"  {score:<8.1f} | {p_meta:<25} | {phrase[:35]:<35} | Pol:{p_pol:+.1f}")
            print("  " + "-"*85)
            print("  Notice 'Mat: +0.xx' - that is the Semantic Matrix Cosine Similarity.\n")
            continue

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
            chat_debug_mode = "-c" in parts
            contrastive_wave_train(n, brain, chat_mode=chat_debug_mode)
            continue
            
        if user_input.lower().startswith("ingest ") or user_input.lower().startswith("injest "):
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

        reply, out_wave, out_energy, out_dir, shape_sim, out_pol, in_state, out_state = \
            get_rhythm_reply(user_input, brain, prev_ctx)

        in_wave, in_energy = calculate_rhythm(user_input, brain["weights"])
        in_dir = detect_direction(user_input, clean_text(user_input), in_wave)
        in_pol = detect_polarity(clean_text(user_input))

        prev_ctx = {"energy": in_energy, "polarity": in_pol, "direction": in_dir}

        print(f"  [Your State]  KE:{in_state[0]:.1f}  PE:{in_state[1]:.1f}  Phase:{in_state[2]:+.1f}  Force:{in_state[3]:+.1f}")
        print(f"  [AI   State]  KE:{out_state[0]:.1f}  PE:{out_state[1]:.1f}  Phase:{out_state[2]:+.1f}  Force:{out_state[3]:+.1f}  | Match:{shape_sim}%")
        print(render_ascii_wave(in_wave, "Your Wave"))
        print(render_ascii_wave(out_wave, "AI Wave  "))
        print(f"AI: {reply}\n")

if __name__ == "__main__":
    run_chat()