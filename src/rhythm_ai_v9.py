import json
import math
import os
import random
import time

MEMORY_FILE = "rhythm_memory_v9.json"

DEFAULT_WEIGHTS = {
    'h': 16.0, 'k': 16.0, 't': 16.0, 'y': 16.0, 'p': 16.0, 'b': 16.0, 'd': 16.0, 'g': 16.0,
    'l': 8.0, 'm': 8.0, 'n': 8.0, 's': 8.0, 'r': 8.0, 'v': 8.0, 'w': 8.0, 'z': 8.0, 'f': 8.0, 'c': 8.0,
    'a': 4.0, 'e': 4.0, 'i': 2.0, 'o': 6.0, 'u': 2.0,
    'j': 12.0, 'q': 14.0, 'x': 12.0,
    ' ': 0.0
}

HARD_CONSONANTS = set("hktpbdgjqx")
VOWELS = set("aeiouy")

NEG_AXIS = {
    "sick", "tired", "sleepy", "sad", "bad", "hurt", "hurts", "sore", "stressed",
    "stress", "bored", "hungry", "starving", "hard", "tricky", "bug", "stuck",
    "late", "sorry", "missed", "impossible", "problem", "worries", "no", "not",
    "never", "havent", "wont", "cant", "cold", "rain", "pain", "exhausted",
    "lonely", "anxious", "upset", "down", "rough", "awful", "terrible", "headache",
    "fever", "weak", "drained", "overwhelmed", "frustrated", "angry"
}

POS_AXIS = {
    "good", "great", "awesome", "nice", "cool", "happy", "glad", "love", "loved",
    "amazing", "best", "fun", "super", "productive", "well", "fine", "okay",
    "thanks", "thank", "welcome", "smooth", "incredible", "perfectly", "ready",
    "fresh", "warm", "sunny", "clean", "excited", "yes", "yeah", "enjoy", "chill",
    "hope", "better", "soon", "rest", "easy", "care", "relax", "breathe", "here"
}

STOP_ENDERS = {
    "to", "the", "a", "an", "and", "or", "in", "on", "at", "for", "with",
    "my", "your", "is", "are", "was", "were", "been", "have", "has", "had",
    "do", "does", "did", "will", "would", "can", "could", "should", "about",
    "from", "into", "of", "that", "which", "who", "if", "because", "while",
    "when", "where", "as", "but", "so", "im", "ive", "youre", "we", "i"
}

QUESTION_WORDS = {
    "who", "what", "when", "where", "why", "how",
    "are", "is", "do", "does", "did", "can", "could",
    "will", "would", "should", "have", "has", "sup", "whats"
}

def load_brain():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            data.setdefault("contrastive_steps", 0)
            data.setdefault("raw_sentences", [])
            data.setdefault("vocab", [])
            data.setdefault("bigrams", {})
            data.setdefault("trigrams", {})
            data.setdefault("starters", [])
            data.setdefault("enders", [])
            return data
    return {
        "weights": DEFAULT_WEIGHTS.copy(),
        "raw_sentences": [],
        "vocab": [],
        "bigrams": {},
        "trigrams": {},
        "starters": [],
        "enders": [],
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
        weights[k] = round(max(1.5, min(20.0, weights[k] * scale)), 3)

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
        if w in NEG_AXIS:
            pol -= 8.0
        elif w in POS_AXIS:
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
    beat_diff = abs(chord_a[0] - chord_b[0]) * 0.45
    melody_diff = abs(chord_a[1] - chord_b[1]) * 0.55
    phase_residual = abs(chord_a[2] + chord_b[2]) * 0.35
    if chord_a[3] < -2.0 and chord_b[3] > 4.0:
        pol_tension = 45.0
    else:
        pol_tension = abs(chord_a[3] - chord_b[3]) * 0.8

    return round(beat_diff + melody_diff + phase_residual + pol_tension, 3)

def absorb_raw_text(text, brain):
    clean = clean_text(text)
    words = clean.split()
    if len(words) < 2:
        return

    if clean not in brain["raw_sentences"]:
        brain["raw_sentences"].append(clean)

    if words[0] not in STOP_ENDERS and words[0] not in brain["starters"]:
        brain["starters"].append(words[0])
    if words[-1] not in STOP_ENDERS and words[-1] not in brain["enders"]:
        brain["enders"].append(words[-1])

    for w in words:
        if w not in brain["vocab"]:
            brain["vocab"].append(w)

    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        brain["bigrams"].setdefault(w1, {})
        brain["bigrams"][w1][w2] = brain["bigrams"][w1].get(w2, 0) + 1

        if i < len(words) - 2:
            bi = f"{w1} {w2}"
            w3 = words[i + 2]
            brain["trigrams"].setdefault(bi, {})
            brain["trigrams"][bi][w3] = brain["trigrams"][bi].get(w3, 0) + 1

def contrastive_wave_train(cycles, brain):
    sents = brain["raw_sentences"]
    if len(sents) < 4:
        print("  [System] Ingest at least 4 lines of raw text first.\n")
        return

    print(f"  [Contrastive Training] Running {cycles} wave-resonance cycles...")
    weights = brain["weights"]
    lr = 0.04
    improved = 0

    for step in range(cycles):
        idx = random.randint(0, len(sents) - 2)
        sent_a = sents[idx]
        sent_real_b = sents[idx + 1]
        sent_fake_c = sents[random.randint(0, len(sents) - 1)]
        if sent_fake_c == sent_real_b:
            continue

        ca = compute_chord(sent_a, weights)
        cb = compute_chord(sent_real_b, weights)
        cc = compute_chord(sent_fake_c, weights)

        t_real = chord_tension(ca, cb)
        t_fake = chord_tension(ca, cc)

        if t_real + 10.0 >= t_fake:
            sign_b = 1.0 if (ca[0] + ca[1]) > (cb[0] + cb[1]) else -1.0
            for ch in sent_real_b:
                if ch in weights and ch != " ":
                    weights[ch] += lr * sign_b

            sign_c = -1.0 if (ca[0] + ca[1]) > (cc[0] + cc[1]) else 1.0
            for ch in sent_fake_c:
                if ch in weights and ch != " ":
                    weights[ch] += lr * sign_c * 0.7

            improved += 1

        if step % 25 == 0:
            normalize_weights(weights)

        brain["contrastive_steps"] += 1

    normalize_weights(weights)
    save_brain(brain)
    print(f"  [Training Complete] Total steps: {brain['contrastive_steps']} | Wave adjustments: {improved} | Mean weight locked at 8.5\n")

def generate_by_wave_interference(user_text, brain):
    weights = brain["weights"]
    clean_in = clean_text(user_text)
    in_words = set(clean_in.split())
    target_chord = compute_chord(clean_in, weights)

    if target_chord == [0.0, 0.0, 0.0, 0.0]:
        return "say something first!", target_chord, [0.0, 0.0, 0.0, 0.0], 0.0

    desired_beat = max(24.0, target_chord[0] * 0.95)
    desired_melody = max(18.0, target_chord[1] * 0.95)
    desired_phase = -target_chord[2] * 0.85
    desired_pol = -6.0 if target_chord[3] < -2.0 else (4.0 if target_chord[3] > 2.0 else 0.0)
    goal_chord = [desired_beat, desired_melody, desired_phase, desired_pol]

    starters = [w for w in brain["starters"] if w not in STOP_ENDERS] or brain["vocab"]
    enders = set(brain["enders"])
    if not starters:
        return "feed me any text file first using ingest!", target_chord, [0.0, 0.0, 0.0, 0.0], 0.0

    is_question = ("?" in user_text) or (clean_in.split()[0] in QUESTION_WORDS)
    if is_question:
        starters = [w for w in starters if w not in QUESTION_WORDS] or starters

    scored_starts = []
    for w in starters:
        w_chord = compute_chord(w, weights)
        overlap_pen = 12.0 if w in in_words else 0.0
        pol_pen = 0.0
        if target_chord[3] < -2.0 and w in {"awesome", "nice", "cool", "great", "congrats", "fun"}:
            pol_pen = 40.0
        dist = abs(w_chord[0] - desired_beat * 0.3) + abs(w_chord[1] - desired_melody * 0.3) + overlap_pen + pol_pen
        scored_starts.append((dist, w))
    scored_starts.sort(key=lambda x: x[0])

    best_sentence = ""
    best_final_tension = 999999.0
    best_out_chord = [0.0, 0.0, 0.0, 0.0]

    for _, start_w in scored_starts[:5]:
        chosen = [start_w]
        curr_text = start_w

        for _ in range(9):
            curr_chord = compute_chord(curr_text, weights)
            curr_tension = chord_tension(goal_chord, curr_chord)

            if len(chosen) >= 3 and curr_tension < 18.0 and chosen[-1] not in STOP_ENDERS:
                break

            tri_key = f"{chosen[-2]} {chosen[-1]}" if len(chosen) >= 2 else ""
            next_map = brain["trigrams"].get(tri_key) or brain["bigrams"].get(chosen[-1], {})
            if not next_map:
                break

            candidates = []
            for next_w, freq in next_map.items():
                test_text = f"{curr_text} {next_w}"
                test_chord = compute_chord(test_text, weights)
                new_tension = chord_tension(goal_chord, test_chord)

                tension_drop = curr_tension - new_tension
                grammar_boost = math.log1p(freq) * 3.5
                ender_bonus = 4.0 if (len(chosen) >= 2 and next_w in enders and new_tension < 28.0) else 0.0
                repeat_pen = 10.0 if next_w in chosen else 0.0

                score = tension_drop + grammar_boost + ender_bonus - repeat_pen
                candidates.append((score, next_w, new_tension))

            candidates.sort(key=lambda x: x[0], reverse=True)
            top_cands = candidates[:min(3, len(candidates))]
            weights_pick = [max(0.1, c[0] + 20.0) for c in top_cands]
            picked_w = random.choices([c[1] for c in top_cands], weights=weights_pick, k=1)[0]

            chosen.append(picked_w)
            curr_text = " ".join(chosen)

        while len(chosen) > 1 and chosen[-1] in STOP_ENDERS:
            chosen.pop()

        final_text = " ".join(chosen)
        if len(chosen) >= 2 and final_text != clean_in:
            f_chord = compute_chord(final_text, weights)
            f_tension = chord_tension(goal_chord, f_chord)
            if f_tension < best_final_tension:
                best_final_tension = f_tension
                best_sentence = final_text
                best_out_chord = f_chord

    if not best_sentence:
        best_sentence = scored_starts[0][1]
        best_out_chord = compute_chord(best_sentence, weights)
        best_final_tension = chord_tension(goal_chord, best_out_chord)

    return best_sentence, target_chord, best_out_chord, best_final_tension

def ingest_file(filepath, brain):
    if not os.path.exists(filepath):
        print(f"  [System] File not found: {filepath}\n")
        return
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if clean_text(line)]
    for line in lines:
        absorb_raw_text(line, brain)
    save_brain(brain)
    print(
        f"  [Ingested Raw Text] {len(lines)} lines | Vocab: {len(brain['vocab'])} words | "
        f"Trigrams: {len(brain['trigrams'])} | Bigrams: {len(brain['bigrams'])}\n"
    )

def run_benchmark(brain):
    samples = ["hi", "you okay", "am sick", "nothing new", "how does wave interference work"]
    t0 = time.perf_counter()
    iters = 300
    for i in range(iters):
        generate_by_wave_interference(samples[i % len(samples)], brain)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_reply_us = (elapsed_ms * 1000.0) / iters
    print(f"  [Speed Benchmark] {iters} wave-interference replies in {elapsed_ms:.2f} ms ({per_reply_us:.1f} microseconds/reply)\n")

def run_chat():
    brain = load_brain()
    print("=== RHYTHM AI v9 (4-CHANNEL CHORD + CONTRASTIVE WAVE INTERFERENCE) ===")
    print("No saved reply bank. Generates word-by-word by resolving standing-wave tension.")
    print("Commands:")
    print("  ingest <file.txt>   -> Feed ANY raw text (books, subtitles, chat — no Q&A format needed)")
    print("  train <number>      -> Run Contrastive Wave Training (e.g. 'train 5000')")
    print("  bench               -> Benchmark word-by-word wave synthesis speed")
    print("  weights             -> View normalized letter weights (locked around mean 8.5)")
    print("  quit                -> Save and exit\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            save_brain(brain)
            print("Brain saved to rhythm_memory_v9.json. Goodbye!")
            break

        if user_input.lower() == "weights":
            print("  [Normalized Weights]:", brain["weights"], "\n")
            continue

        if user_input.lower() == "bench":
            run_benchmark(brain)
            continue

        if user_input.lower().startswith("train"):
            parts = user_input.split()
            cycles = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 2000
            contrastive_wave_train(cycles, brain)
            continue

        if user_input.lower().startswith("ingest "):
            path = user_input[7:].strip()
            ingest_file(path, brain)
            continue

        absorb_raw_text(user_input, brain)
        save_brain(brain)

        reply, in_chord, out_chord, tension = generate_by_wave_interference(user_input, brain)
        print(f"  [Input Chord]  Beat: {in_chord[0]} | Melody: {in_chord[1]} | Phase: {in_chord[2]:+} | Polarity: {in_chord[3]:+}")
        print(f"  [Reply Chord]  Beat: {out_chord[0]} | Melody: {out_chord[1]} | Phase: {out_chord[2]:+} | Polarity: {out_chord[3]:+} | Residual Tension: {tension}")
        print(f"AI: {reply}\n")

if __name__ == "__main__":
    run_chat()
