import json
import os
import random

MEMORY_FILE = "rhythm_memory_v6.json"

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

INCOMPLETE_ENDERS = {
    "to", "the", "a", "an", "and", "or", "in", "on", "at", "for", "with",
    "my", "your", "is", "are", "was", "were", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "can", "could", "should",
    "about", "from", "into", "of", "that", "which", "who", "whom", "whose",
    "if", "because", "while", "when", "where", "than", "as", "but", "so",
    "im", "ive", "youre", "hes", "shes", "theyre", "we", "i", "he", "she", "they"
}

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
        "self_play_cycles": 0
    }

def save_brain(brain):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(brain, f, indent=2)

def clean_text(text):
    return " ".join("".join(c for c in text.lower() if c.isalpha() or c == " ").split())

def is_complete_thought(clean_str):
    """Prevents dangling half-sentences like 'was about', 'ive been', or 'do you'."""
    words = clean_str.split()
    if not words:
        return False
    if len(words) == 1:
        # Single-word replies must be standalone interjections/adjectives/nouns, not auxiliary verbs
        return words[0] not in INCOMPLETE_ENDERS and words[0] not in QUESTION_STARTERS
    if words[-1] in INCOMPLETE_ENDERS:
        return False
    # Avoid 2-word question stubs like "do you", "are you", "can i"
    if len(words) == 2 and words[0] in QUESTION_STARTERS and words[1] in {"you", "i", "we", "they", "it", "he", "she"}:
        return False
    return True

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
    """Learns words and bigram grammar transitions; only adds verified replies to reply_bank."""
    clean = clean_text(raw_text)
    if not clean:
        return
    wave, _ = calculate_rhythm(clean, brain["weights"])
    direction = detect_direction(raw_text, clean, wave)
    brain["phrase_modes"][clean] = direction

    if add_to_reply_bank and is_complete_thought(clean):
        if clean not in brain["reply_bank"]:
            brain["reply_bank"].append(clean)

    words = clean.split()
    if len(words) >= 2 or is_complete_thought(clean):
        if words[0] not in brain["word_starters"]:
            brain["word_starters"].append(words[0])
        if words[-1] not in brain["word_enders"] and words[-1] not in INCOMPLETE_ENDERS:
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
    # Prompt teaches grammar; Reply goes into reply_bank (anti-echo separation!)
    absorb_grammar(raw_prompt, brain, add_to_reply_bank=False)
    absorb_grammar(raw_reply, brain, add_to_reply_bank=True)
    brain["pair_links"].setdefault(p_clean, [])
    if r_clean not in brain["pair_links"][p_clean]:
        brain["pair_links"][p_clean].append(r_clean)

def synthesize_complete_wave(target_energy, target_shape, desired_direction, seed_words, brain):
    """Synthesizes a grammatically complete phrase matching target energy, wave shape, and direction."""
    weights = brain["weights"]
    word_trans = brain["word_transitions"]
    starters = brain["word_starters"] or brain["real_words"]
    enders = set(brain["word_enders"])
    if not starters:
        return ""

    if desired_direction == "FALLING":
        valid_starters = [w for w in starters if w not in QUESTION_STARTERS] or starters
    else:
        valid_starters = [w for w in starters if w in QUESTION_STARTERS] or starters

    first_bin = target_shape[0] if target_shape else 0.5
    scored_starters = []
    for w in valid_starters:
        _, w_e = calculate_rhythm(w, weights)
        overlap_pen = 6.0 if w in seed_words else 0.0
        scored_starters.append((abs(w_e - (target_energy * 0.35 * first_bin + 6.0)) + overlap_pen, w))
    scored_starters.sort(key=lambda x: x[0])

    # Try up to 5 starter paths to find one that finishes as a complete thought
    for _, start_word in scored_starters[:5]:
        chosen = [start_word]
        _, current_energy = calculate_rhythm(start_word, weights)
        current_word = start_word

        for _ in range(8):
            if current_energy >= target_energy - 4.0 and is_complete_thought(" ".join(chosen)):
                break
            remaining = target_energy - current_energy
            bi_key = f"{chosen[-2]} {chosen[-1]}" if len(chosen) >= 2 else ""
            next_map = word_trans.get(bi_key) or word_trans.get(current_word, {})
            if not next_map:
                break

            options = list(next_map.keys())
            scores = []
            for w in options:
                _, w_e = calculate_rhythm(w, weights)
                if current_energy + w_e > target_energy + 14.0:
                    scores.append(0.02)
                    continue
                rhythm_fit = 1.0 / (1.0 + abs(w_e - remaining))
                grammar_freq = next_map[w]
                ender_bonus = 2.5 if (w in enders and (current_energy + w_e) >= target_energy * 0.7) else 1.0
                scores.append(rhythm_fit * grammar_freq * ender_bonus)

            next_word = random.choices(options, weights=scores, k=1)[0]
            _, nw_e = calculate_rhythm(next_word, weights)
            if current_energy + nw_e > target_energy + 16.0 and is_complete_thought(" ".join(chosen)):
                break

            chosen.append(next_word)
            current_energy += nw_e
            current_word = next_word

            if is_complete_thought(" ".join(chosen)) and current_energy >= target_energy * 0.78:
                break

        while len(chosen) > 1 and chosen[-1] in INCOMPLETE_ENDERS:
            chosen.pop()

        candidate = " ".join(chosen)
        if is_complete_thought(candidate):
            return candidate

    return ""

def get_rhythm_reply(raw_user_text, brain):
    weights = brain["weights"]
    clean_in = clean_text(raw_user_text)
    input_wave, input_energy = calculate_rhythm(clean_in, weights)

    if not input_wave:
        return "say something first!", [], 0.0, "FALLING", 0.0

    in_direction = detect_direction(raw_user_text, clean_in, input_wave)
    in_shape = get_wave_contour(clean_in, weights)
    desired_direction = "FALLING" if in_direction == "RISING" else random.choice(["FALLING", "FALLING", "RISING"])

    last_beat = input_wave[-1]
    start_punchy = last_beat <= 4.0
    target_energy = input_energy + 2.0 if start_punchy else max(8.0, input_energy - 2.0)

    # 1. Exact paired links (if trained via corpus or 'fix')
    if clean_in in brain["pair_links"] and brain["pair_links"][clean_in]:
        linked = brain["pair_links"][clean_in]
        best_linked = min(
            linked,
            key=lambda p: abs(target_energy - calculate_rhythm(p, weights)[1])
        )
        r_wave, r_energy = calculate_rhythm(best_linked, weights)
        r_dir = brain["phrase_modes"].get(best_linked, detect_direction(best_linked, best_linked, r_wave))
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, get_wave_contour(best_linked, weights))) * 100, 1)
        return best_linked, r_wave, r_energy, r_dir, shape_sim

    # 2. Score ONLY verified complete replies in reply_bank (zero echo of user inputs)
    in_words = set(clean_in.split())
    scored = []
    for phrase in brain["reply_bank"]:
        if phrase == clean_in or not is_complete_thought(phrase):
            continue
        p_wave, p_energy = calculate_rhythm(phrase, weights)
        p_dir = brain["phrase_modes"].get(phrase, detect_direction(phrase, phrase, p_wave))
        p_shape = get_wave_contour(phrase, weights)

        energy_diff = abs(target_energy - p_energy)
        shape_diff = compare_wave_shapes(in_shape, p_shape) * 26.0
        direction_penalty = 0.0 if p_dir == desired_direction else 16.0
        momentum_bonus = -3.0 if (start_punchy and p_wave and p_wave[0] >= 14.0) else 0.0
        overlap_penalty = len(in_words & set(phrase.split())) * 4.0

        total_score = energy_diff + shape_diff + direction_penalty + momentum_bonus + overlap_penalty
        scored.append((total_score, phrase, p_wave, p_energy, p_dir, p_shape))

    scored.sort(key=lambda x: x[0])

    if scored and scored[0][0] <= 18.0 and random.random() < 0.72:
        _, reply, r_wave, r_energy, r_dir, r_shape = random.choice(scored[:2])
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, r_shape)) * 100, 1)
        return reply, r_wave, r_energy, r_dir, shape_sim

    # 3. Synthesize a complete grammatical thought matching wave shape & direction
    synth = synthesize_complete_wave(target_energy, in_shape, desired_direction, in_words, brain)
    if synth and synth != clean_in:
        r_wave, r_energy = calculate_rhythm(synth, weights)
        r_dir = detect_direction(synth, synth, r_wave)
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, get_wave_contour(synth, weights))) * 100, 1)
        return synth, r_wave, r_energy, r_dir, shape_sim

    if scored:
        _, reply, r_wave, r_energy, r_dir, r_shape = scored[0]
        shape_sim = round((1.0 - compare_wave_shapes(in_shape, r_shape)) * 100, 1)
        return reply, r_wave, r_energy, r_dir, shape_sim

    return "...", [], 0.0, "FALLING", 0.0

def train_fix(raw_user_text, raw_ideal_reply, brain, lr=0.45):
    learn_pair(raw_user_text, raw_ideal_reply, brain)

    weights = brain["weights"]
    in_wave, in_energy = calculate_rhythm(raw_user_text, weights)
    if not in_wave:
        return

    last_beat = in_wave[-1]
    target_energy = in_energy + 2.0 if last_beat <= 4.0 else max(8.0, in_energy - 2.0)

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

    print(f"  [Self-Training] Running {cycles} complete-clause rhythm cycles...")
    tuned_count = 0

    for _ in range(cycles):
        seed = random.choice(brain["reply_bank"])
        in_wave, in_energy = calculate_rhythm(seed, brain["weights"])
        if not in_wave:
            continue

        in_dir = brain["phrase_modes"].get(seed, detect_direction(seed, seed, in_wave))
        desired_dir = "FALLING" if in_dir == "RISING" else "FALLING"
        in_shape = get_wave_contour(seed, brain["weights"])

        start_punchy = in_wave[-1] <= 4.0
        target_energy = in_energy + 2.0 if start_punchy else max(8.0, in_energy - 2.0)

        candidate = synthesize_complete_wave(target_energy, in_shape, desired_dir, set(seed.split()), brain)
        if not candidate or candidate == seed:
            continue

        _, c_energy = calculate_rhythm(candidate, brain["weights"])
        c_shape = get_wave_contour(candidate, brain["weights"])
        rhythm_error = abs(target_energy - c_energy)
        shape_error = compare_wave_shapes(in_shape, c_shape)

        if rhythm_error <= 8.0 and shape_error <= 0.35:
            weights = brain["weights"]
            clean_cand = "".join(c for c in candidate if c in weights and c != " ")
            if clean_cand:
                err = target_energy - c_energy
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
            # Prompt line: absorb grammar only (keeps reply_bank clean of raw questions)
            absorb_grammar(line, brain, add_to_reply_bank=False)
        else:
            # Reply line: absorb grammar + add to reply_bank + pair with prompt
            learn_pair(raw_lines[i - 1], line, brain)

    save_brain(brain)
    print(
        f"  [Ingested] {len(raw_lines)} lines | Clean replies: {len(brain['reply_bank'])} | "
        f"Bigram paths: {len(brain['word_transitions'])} | Pairs: {len(brain['pair_links'])}\n"
    )

def run_chat():
    brain = load_brain()
    print("=== RHYTHM AI v6 (COMPLETE CLAUSE + ANTI-ECHO + MIXED WAVE) ===")
    print("Commands:")
    print("  ingest <file.txt>   -> Absorb mixed short/long dialogue pairs")
    print("  dream <number>      -> Self-train weights on complete wave clauses")
    print("  fix <better reply>  -> Lock in a better reply & tune rhythm weights")
    print("  weights             -> View learned letter weights")
    print("  quit                -> Save and exit\n")

    last_user_msg = None

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            save_brain(brain)
            print("Brain saved to rhythm_memory_v6.json. Goodbye!")
            break

        if user_input.lower() == "weights":
            print("  [Weights]:", brain["weights"], "\n")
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

        # Absorb user input into grammar ONLY (never into reply_bank -> zero echoing)
        absorb_grammar(user_input, brain, add_to_reply_bank=False)
        save_brain(brain)
        last_user_msg = user_input

        in_wave, in_energy = calculate_rhythm(user_input, brain["weights"])
        in_dir = detect_direction(user_input, clean_text(user_input), in_wave)
        reply, out_wave, out_energy, out_dir, shape_sim = get_rhythm_reply(user_input, brain)

        print(f"  [Your Rhythm]  Energy: {in_energy} | Direction: {in_dir} | Wave: {in_wave}")
        print(f"  [AI Rhythm]    Energy: {out_energy} | Direction: {out_dir} | Shape Match: {shape_sim}% | Wave: {out_wave}")
        print(f"AI: {reply}\n")

if __name__ == "__main__":
    run_chat()
