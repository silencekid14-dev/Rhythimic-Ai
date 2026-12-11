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
            return json.load(f)
    return {
        "weights": DEFAULT_WEIGHTS.copy(),
        "learned_phrases": [],
        "transitions": {}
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

def generate_wave_word(target_energy, start_soft, brain):
    weights = brain["weights"]
    transitions = brain["transitions"]
    if not transitions:
        return "..."
    
    # Pick starting letter based on momentum
    candidates = list(transitions.keys())
    candidates = [c for c in candidates if c != " "]
    if not candidates:
        return "..."
        
    if start_soft:
        candidates.sort(key=lambda c: abs(weights.get(c, 8.0) - 16.0))
    else:
        candidates.sort(key=lambda c: abs(weights.get(c, 8.0) - 8.0))
        
    current_char = random.choice(candidates[:max(1, len(candidates)//2)])
    word = current_char
    current_energy = weights.get(current_char, 8.0)
    
    for _ in range(18):
        if current_energy >= target_energy - 2:
            break
        next_options = transitions.get(current_char, {})
        if not next_options:
            break
        remaining = target_energy - current_energy
        best_next = min(
            next_options.keys(),
            key=lambda c: abs(weights.get(c, 4.0) - remaining) - (next_options[c] * 0.5)
        )
        if best_next == " " and len(word) >= 2 and current_energy >= target_energy * 0.6:
            break
        word += best_next
        current_energy += weights.get(best_next, 4.0)
        current_char = best_next
        
    return word.strip()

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

    # Use learned phrase if rhythm match is close; otherwise synthesize via rhythm wave
    if scored and scored[0][0] <= 12.0:
        top = scored[:2]
        _, reply, r_wave, r_energy = random.choice(top)
        return reply, r_wave, r_energy
    else:
        synth = generate_wave_word(target_energy, start_punchy, brain)
        r_wave, r_energy = calculate_rhythm(synth, weights)
        return synth, r_wave, r_energy

def train_fix(user_text, ideal_reply, brain):
    """Adjusts letter weights so the ideal reply matches the input's target rhythm."""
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
    
    # Distribute rhythm correction across the letters of the target reply
    step = (error / len(clean_reply)) * 0.5
    for char in clean_reply:
        weights[char] = round(max(1.0, min(24.0, weights[char] + step)), 2)
        
    save_brain(brain)

def run_chat():
    brain = load_brain()
    print("=== SELF-LEARNING RHYTHM AI ===")
    print("Starts with ZERO vocabulary. It learns from everything you type.")
    print("Commands:")
    print("  fix <better reply>  -> Corrects the AI's last reply & tunes letter weights")
    print("  train <in> => <out> -> Directly teaches a rhythm pair")
    print("  weights             -> View current learned letter weights")
    print("  quit                -> Save and exit\n")

    last_user_msg = None

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            save_brain(brain)
            print("Brain saved to rhythm_memory.json. Goodbye!")
            break

        if user_input.lower() == "weights":
            print("  [Learned Letter Weights]:", brain["weights"], "\n")
            continue

        if user_input.lower().startswith("fix "):
            if not last_user_msg:
                print("  [System] Say something to the AI first before using 'fix'.\n")
                continue
            correction = user_input[4:].strip()
            train_fix(last_user_msg, correction, brain)
            _, new_energy = calculate_rhythm(correction, brain["weights"])
            print(f"  [Trained!] Adjusted letter weights so '{correction}' (Energy: {new_energy}) fits '{last_user_msg}'.\n")
            continue

        if user_input.lower().startswith("train ") and "=>" in user_input:
            parts = user_input[6:].split("=>", 1)
            in_phrase = parts[0].strip()
            out_phrase = parts[1].strip()
            train_fix(in_phrase, out_phrase, brain)
            print(f"  [Trained!] Learned '{in_phrase}' -> '{out_phrase}' and updated rhythm weights.\n")
            continue

        # Absorb user input into memory, then generate reply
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
