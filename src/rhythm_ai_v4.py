import json
import os
import random

MEMORY_FILE = "rhythm_memory_v4.json"

DEFAULT_WEIGHTS = {
    'h': 16.0, 'k': 16.0, 't': 16.0, 'y': 16.0, 'p': 16.0, 'b': 16.0, 'd': 16.0, 'g': 16.0,
    'l': 8.0, 'm': 8.0, 'n': 8.0, 's': 8.0, 'r': 8.0, 'v': 8.0, 'w': 8.0, 'z': 8.0, 'f': 8.0, 'c': 8.0,
    'a': 4.0, 'e': 4.0, 'i': 2.0, 'o': 6.0, 'u': 2.0,
    ' ': 0.0
}

def load_brain():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            data.setdefault("self_play_cycles", 0)
            data.setdefault("real_words", [])
            data.setdefault("word_transitions", {})
            data.setdefault("pair_links", {})
            return data
    return {
        "weights": DEFAULT_WEIGHTS.copy(),
        "learned_phrases": [],
        "real_words": [],
        "word_transitions": {},
        "pair_links": {},
        "self_play_cycles": 0
    }

def save_brain(brain):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(brain, f, indent=2)

def clean_text(text):
    return " ".join("".join(c for c in text.lower() if c.isalpha() or c == " ").split())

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

def absorb_text(text, brain):
    clean = clean_text(text)
    if not clean:
        return
    if clean not in brain["learned_phrases"]:
        brain["learned_phrases"].append(clean)

    words = clean.split()
    for w in words:
        if w not in brain["real_words"]:
            brain["real_words"].append(w)

    for i in range(len(words) - 1):
        curr_w = words[i]
        next_w = words[i + 1]
        brain["word_transitions"].setdefault(curr_w, {})
        brain["word_transitions"][curr_w][next_w] = brain["word_transitions"][curr_w].get(next_w, 0) + 1

def learn_pair(prompt_text, reply_text, brain):
    p_clean = clean_text(prompt_text)
    r_clean = clean_text(reply_text)
    if not p_clean or not r_clean:
        return
    absorb_text(p_clean, brain)
    absorb_text(r_clean, brain)
    brain["pair_links"].setdefault(p_clean, [])
    if r_clean not in brain["pair_links"][p_clean]:
        brain["pair_links"][p_clean].append(r_clean)

def synthesize_real_phrase(target_energy, start_punchy, seed_words, brain):
    """Builds a brand-new phrase strictly from real learned words, guided by rhythm wave math."""
    weights = brain["weights"]
    real_words = brain["real_words"]
    word_trans = brain["word_transitions"]
    if not real_words:
        return ""

    # Prefer words connected to seed words or matching initial rhythm beat
    candidates = []
    for w in seed_words:
        if w in word_trans:
            candidates.extend(word_trans[w].keys())
    if not candidates:
        candidates = real_words[:]

    if start_punchy:
        candidates.sort(key=lambda w: abs(weights.get(w[0], 8.0) - 16.0))
    else:
        candidates.sort(key=lambda w: abs(weights.get(w[0], 8.0) - 8.0))

    current_word = random.choice(candidates[:max(1, min(6, len(candidates)))])
    chosen_words = [current_word]
    _, current_energy = calculate_rhythm(current_word, weights)

    for _ in range(7):
        if current_energy >= target_energy - 4.0:
            break
        remaining = target_energy - current_energy
        next_map = word_trans.get(current_word, {})

        if next_map:
            options = list(next_map.keys())
            scores = []
            for w in options:
                _, w_energy = calculate_rhythm(w, weights)
                if current_energy + w_energy > target_energy + 12.0:
                    scores.append(0.05)
                else:
                    rhythm_fit = 1.0 / (1.0 + abs(w_energy - remaining))
                    freq_fit = next_map[w]
                    scores.append(rhythm_fit * freq_fit)
            next_word = random.choices(options, weights=scores, k=1)[0]
        else:
            # Pick a real word whose rhythm energy fits the remaining wave budget
            fit_words = sorted(
                real_words,
                key=lambda w: abs(calculate_rhythm(w, weights)[1] - remaining)
            )
            next_word = random.choice(fit_words[:max(1, min(5, len(fit_words)))])

        _, nw_energy = calculate_rhythm(next_word, weights)
        if current_energy + nw_energy > target_energy + 14.0 and len(chosen_words) >= 1:
            break

        chosen_words.append(next_word)
        current_energy += nw_energy
        current_word = next_word

    return " ".join(chosen_words)

def get_rhythm_reply(user_text, brain):
    weights = brain["weights"]
    clean_in = clean_text(user_text)
    input_wave, input_energy = calculate_rhythm(clean_in, weights)

    if not input_wave:
        return "say something first!", [], 0.0

    last_beat = input_wave[-1]
    start_punchy = last_beat <= 4.0
    target_energy = input_energy + 2.0 if start_punchy else max(6.0, input_energy - 2.0)

    # 1. Check direct conversational rhythm links first
    if clean_in in brain["pair_links"] and brain["pair_links"][clean_in]:
        linked = brain["pair_links"][clean_in]
        best_linked = min(
            linked,
            key=lambda p: abs(target_energy - calculate_rhythm(p, weights)[1])
        )
        r_wave, r_energy = calculate_rhythm(best_linked, weights)
        return best_linked, r_wave, r_energy

    # 2. Score real learned phrases by rhythm balance + word overlap penalty (avoid echoing)
    in_words = set(clean_in.split())
    scored = []
    for phrase in brain["learned_phrases"]:
        if phrase == clean_in:
            continue
        p_wave, p_energy = calculate_rhythm(phrase, weights)
        diff = abs(target_energy - p_energy)
        bonus = -3.0 if (start_punchy and p_wave and p_wave[0] >= 14.0) else 0.0
        # Slight penalty if it just repeats the exact same words back
        p_words = set(phrase.split())
        overlap_penalty = len(in_words & p_words) * 2.5
        scored.append((diff + bonus + overlap_penalty, phrase, p_wave, p_energy))

    scored.sort(key=lambda x: x[0])

    # 3. Either pick a top rhythm-matched real phrase or compose a new one from real words
    if scored and scored[0][0] <= 8.0 and random.random() < 0.65:
        _, reply, r_wave, r_energy = random.choice(scored[:2])
        return reply, r_wave, r_energy

    synth = synthesize_real_phrase(target_energy, start_punchy, clean_in.split(), brain)
    if synth and synth != clean_in:
        r_wave, r_energy = calculate_rhythm(synth, weights)
        return synth, r_wave, r_energy

    if scored:
        _, reply, r_wave, r_energy = scored[0]
        return reply, r_wave, r_energy

    return "...", [], 0.0

def train_fix(user_text, ideal_reply, brain, lr=0.45):
    learn_pair(user_text, ideal_reply, brain)

    weights = brain["weights"]
    in_wave, in_energy = calculate_rhythm(user_text, weights)
    if not in_wave:
        return

    last_beat = in_wave[-1]
    target_energy = in_energy + 2.0 if last_beat <= 4.0 else max(6.0, in_energy - 2.0)

    clean_reply = "".join(c for c in ideal_reply.lower() if c in weights and c != " ")
    if not clean_reply:
        return

    _, current_reply_energy = calculate_rhythm(clean_reply, weights)
    error = target_energy - current_reply_energy

    step = (error / len(clean_reply)) * lr
    for char in clean_reply:
        weights[char] = round(max(1.0, min(24.0, weights[char] + step)), 2)

def self_train(cycles, brain):
    """Autonomous self-play loop: tunes letter weights using ONLY real learned words (zero gibberish pollution)."""
    if len(brain["learned_phrases"]) < 2 or len(brain["real_words"]) < 4:
        print("  [System] Ingest a text file or chat a few lines first so it has real words to dream with.\n")
        return

    print(f"  [Self-Training] Running {cycles} clean rhythm cycles (zero-gibberish mode)...")
    tuned_count = 0

    for _ in range(cycles):
        seed = random.choice(brain["learned_phrases"])
        in_wave, in_energy = calculate_rhythm(seed, brain["weights"])
        if not in_wave:
            continue

        start_punchy = in_wave[-1] <= 4.0
        target_energy = in_energy + 2.0 if start_punchy else max(6.0, in_energy - 2.0)

        candidate = synthesize_real_phrase(target_energy, start_punchy, seed.split(), brain)
        if not candidate or candidate == seed:
            continue

        _, c_energy = calculate_rhythm(candidate, brain["weights"])
        rhythm_error = abs(target_energy - c_energy)

        # Tune letter weights without polluting vocabulary with fake strings
        if rhythm_error <= 8.0:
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
    print(f"  [Self-Training Complete] Total cycles: {brain['self_play_cycles']} | Harmonic weight updates: {tuned_count}\n")

def ingest_file(filepath, brain):
    """Absorbs lines and treats adjacent lines in dialogue files as natural call-and-response pairs."""
    if not os.path.exists(filepath):
        print(f"  [System] File not found: {filepath}\n")
        return
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = [clean_text(line) for line in f if clean_text(line)]

    for i, line in enumerate(lines):
        absorb_text(line, brain)
        # Pair every even/odd line as conversational call -> response rhythm
        if i % 2 == 1:
            learn_pair(lines[i - 1], line, brain)

    save_brain(brain)
    print(
        f"  [Ingested] {len(lines)} lines | Real words: {len(brain['real_words'])} | "
        f"Rhythm pairs: {len(brain['pair_links'])}\n"
    )

def run_chat():
    brain = load_brain()
    print("=== RHYTHM AI v4 (CLEAN WAVE + REAL-WORD SYNTHESIS) ===")
    print("Commands:")
    print("  ingest <file.txt>   -> Absorb real words, rhythms, and call-response pairs")
    print("  dream <number>      -> Self-train weights with zero gibberish pollution")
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
            print("Brain saved to rhythm_memory_v4.json. Goodbye!")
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

        absorb_text(user_input, brain)
        save_brain(brain)
        last_user_msg = user_input

        in_wave, in_energy = calculate_rhythm(user_input, brain["weights"])
        reply, out_wave, out_energy = get_rhythm_reply(user_input, brain)

        print(f"  [Your Rhythm]  Wave: {in_wave} | Total Energy: {in_energy}")
        print(f"  [AI Rhythm]    Wave: {out_wave} | Total Energy: {out_energy}")
        print(f"AI: {reply}\n")

if __name__ == "__main__":
    run_chat()
