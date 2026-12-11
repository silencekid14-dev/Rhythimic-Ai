import json
import os
import random

MEMORY_FILE = "rhythm_memory.json"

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
            return data
    return {
        "weights": DEFAULT_WEIGHTS.copy(),
        "learned_phrases": [],
        "transitions": {},
        "self_play_cycles": 0
    }

def save_brain(brain):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(brain, f, indent=2)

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
    clean = "".join(c for c in text.lower() if c.isalpha() or c == " ").strip()
    if not clean:
        return
    if clean not in brain["learned_phrases"]:
        brain["learned_phrases"].append(clean)
    for i in range(len(clean) - 1):
        curr_char = clean[i]
        next_char = clean[i + 1]
        brain["transitions"].setdefault(curr_char, {})
        brain["transitions"][curr_char][next_char] = brain["transitions"][curr_char].get(next_char, 0) + 1

def synthesize_phrase(target_energy, start_punchy, brain):
    weights = brain["weights"]
    transitions = brain["transitions"]
    candidates = [c for c in transitions.keys() if c != " "]
    if not candidates:
        return ""

    if start_punchy:
        candidates.sort(key=lambda c: abs(weights.get(c, 8.0) - 16.0))
    else:
        candidates.sort(key=lambda c: abs(weights.get(c, 8.0) - 8.0))

    current_char = random.choice(candidates[:max(1, len(candidates) // 2)])
    phrase = current_char
    current_energy = weights.get(current_char, 8.0)

    for _ in range(22):
        if current_energy >= target_energy - 1.5:
            break
        next_options = transitions.get(current_char, {})
        if not next_options:
            break

        remaining = target_energy - current_energy
        # Weighted random choice favoring rhythm fit + learned letter flow
        choices = list(next_options.keys())
        scores = []
        for c in choices:
            rhythm_fit = 1.0 / (1.0 + abs(weights.get(c, 4.0) - remaining))
            freq_fit = next_options[c]
            scores.append(rhythm_fit * freq_fit)

        best_next = random.choices(choices, weights=scores, k=1)[0]
        if best_next == " " and len(phrase) >= 2 and current_energy >= target_energy * 0.65:
            break

        phrase += best_next
        current_energy += weights.get(best_next, 4.0)
        current_char = best_next

    return phrase.strip()

def get_rhythm_reply(user_text, brain):
    weights = brain["weights"]
    input_wave, input_energy = calculate_rhythm(user_text, weights)
    if not input_wave:
        return "say something first!", [], 0.0

    last_beat = input_wave[-1]
    start_punchy = last_beat <= 4.0
    target_energy = input_energy + 2.0 if start_punchy else max(6.0, input_energy - 2.0)

    scored = []
    for phrase in brain["learned_phrases"]:
        if phrase == user_text.lower().strip():
            continue
        p_wave, p_energy = calculate_rhythm(phrase, weights)
        diff = abs(target_energy - p_energy)
        bonus = -3.0 if (start_punchy and p_wave and p_wave[0] >= 14.0) else 0.0
        scored.append((diff + bonus, phrase, p_wave, p_energy))

    scored.sort(key=lambda x: x[0])

    if scored and scored[0][0] <= 10.0:
        _, reply, r_wave, r_energy = random.choice(scored[:2])
        return reply, r_wave, r_energy

    synth = synthesize_phrase(target_energy, start_punchy, brain)
    if not synth:
        return "...", [], 0.0
    r_wave, r_energy = calculate_rhythm(synth, weights)
    return synth, r_wave, r_energy

def train_fix(user_text, ideal_reply, brain, lr=0.5):
    absorb_text(user_text, brain)
    absorb_text(ideal_reply, brain)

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
    """Autonomous self-play loop: AI talks to itself, scores rhythm harmony, and tunes its own weights."""
    if len(brain["learned_phrases"]) < 2:
        print("  [System] Give the AI at least 2 seed phrases first so it has rhythm building blocks to dream with.\n")
        return

    print(f"  [Self-Training] Running {cycles} autonomous rhythm cycles...")
    new_discoveries = 0

    for _ in range(cycles):
        seed = random.choice(brain["learned_phrases"])
        in_wave, in_energy = calculate_rhythm(seed, brain["weights"])
        if not in_wave:
            continue

        start_punchy = in_wave[-1] <= 4.0
        target_energy = in_energy + 2.0 if start_punchy else max(6.0, in_energy - 2.0)

        # AI generates a candidate response from its own transition wave
        candidate = synthesize_phrase(target_energy, start_punchy, brain)
        if not candidate or len(candidate) < 2:
            continue

        c_wave, c_energy = calculate_rhythm(candidate, brain["weights"])
        rhythm_error = abs(target_energy - c_energy)

        # Check vowel-consonant wave balance (prevents pure consonant/vowel mush)
        vowels = sum(1 for c in candidate if c in "aeiouy")
        vowel_ratio = vowels / len(candidate)
        healthy_wave = 0.2 <= vowel_ratio <= 0.65

        # Reward & reinforce good rhythm matches automatically
        if rhythm_error <= 6.0 and healthy_wave:
            if candidate not in brain["learned_phrases"]:
                brain["learned_phrases"].append(candidate)
                new_discoveries += 1
            train_fix(seed, candidate, brain, lr=0.15)

        brain["self_play_cycles"] += 1

    save_brain(brain)
    print(f"  [Self-Training Complete] Total cycles: {brain['self_play_cycles']} | New rhythm phrases discovered: {new_discoveries}\n")

def ingest_file(filepath, brain):
    """Feeds any plain .txt file (books, chat logs, lyrics) to absorb rhythm transitions automatically."""
    if not os.path.exists(filepath):
        print(f"  [System] File not found: {filepath}\n")
        return
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]
    for line in lines:
        absorb_text(line, brain)
    save_brain(brain)
    print(f"  [Ingested] Absorbed {len(lines)} lines from '{filepath}'. Total phrases: {len(brain['learned_phrases'])}\n")

def run_chat():
    brain = load_brain()
    print("=== AUTONOMOUS SELF-TRAINING RHYTHM AI ===")
    print("Commands:")
    print("  dream <number>      -> AI talks to itself & self-tunes weights (e.g., 'dream 500')")
    print("  ingest <file.txt>   -> Feed a text file so it absorbs thousands of rhythms at once")
    print("  fix <better reply>  -> Correct its last reply")
    print("  weights             -> View learned letter weights")
    print("  quit                -> Save and exit\n")

    last_user_msg = None

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            save_brain(brain)
            print("Brain saved. Goodbye!")
            break

        if user_input.lower() == "weights":
            print("  [Weights]:", brain["weights"], "\n")
            continue

        if user_input.lower().startswith("dream"):
            parts = user_input.split()
            cycles = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 200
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
            _, new_energy = calculate_rhythm(correction, brain["weights"])
            print(f"  [Trained!] Adjusted weights so '{correction}' (Energy: {new_energy}) fits '{last_user_msg}'.\n")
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
