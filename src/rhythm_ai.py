import random

# 1. Letter Rhythm Weights (Energy Input)
# Hard consonants = High energy (16)
# Soft consonants = Medium energy (8)
# Vowels = Low energy / fade-out (2 to 6)
LETTER_WEIGHTS = {
    'h': 16, 'k': 16, 't': 16, 'y': 16, 'p': 16, 'b': 16, 'd': 16, 'g': 16,
    'l': 8, 'm': 8, 'n': 8, 's': 8, 'r': 8, 'v': 8, 'w': 8, 'z': 8, 'f': 8, 'c': 8,
    'a': 4, 'e': 4, 'i': 2, 'o': 6, 'u': 2,
    ' ': 0
}

# 2. Vocabulary Pool (The "Snap-to-Word" Grid)
# Each response has a natural rhythm energy calculated automatically
VOCABULARY = [
    "hi",
    "yo",
    "hey there",
    "im good",
    "you good",
    "doing good",
    "not much",
    "whats up",
    "all good",
    "pretty chill",
    "how about you",
    "just vibing",
    "tell me more"
]

def calculate_rhythm(text):
    """Converts text into a wave of numbers and calculates total energy."""
    wave = []
    for char in text.lower():
        if char in LETTER_WEIGHTS:
            wave.append(LETTER_WEIGHTS[char])
    total_energy = sum(wave)
    return wave, total_energy

def get_rhythm_reply(user_text):
    """Balances the user's rhythm wave to pick or generate a response."""
    input_wave, input_energy = calculate_rhythm(user_text)
    
    if not input_wave:
        return "say something first!", [], 0

    # Rule of Momentum:
    # If input ends on a quiet note (<= 4), boost target energy to keep conversation alive.
    # Otherwise, mirror the input energy closely.
    last_beat = input_wave[-1]
    if last_beat <= 4:
        target_energy = input_energy + 2
    else:
        target_energy = max(6, input_energy - 2)

    # Score every word in vocabulary based on how close its rhythm is to target_energy
    scored_words = []
    for word in VOCABULARY:
        word_wave, word_energy = calculate_rhythm(word)
        
        # Avoid repeating the exact same word back
        if word.lower() == user_text.lower().strip():
            continue
            
        difference = abs(target_energy - word_energy)
        
        # Bonus if the reply starts with a punchy beat (>= 16) when input ended softly
        momentum_bonus = -3 if (last_beat <= 4 and word_wave and word_wave[0] >= 16) else 0
        
        final_score = difference + momentum_bonus
        scored_words.append((final_score, word, word_wave, word_energy))

    # Sort by best rhythm match (lowest difference score)
    scored_words.sort(key=lambda x: x[0])
    
    # Pick randomly among the top 2 closest rhythm matches for natural variety
    top_matches = scored_words[:2]
    chosen = random.choice(top_matches)
    
    _, reply_text, reply_wave, reply_energy = chosen
    return reply_text, reply_wave, reply_energy

def run_chat():
    print("=== RHYTHM AI PROTOTYPE ===")
    print("Type a message to see its rhythm math and the AI's balanced reply.")
    print("Type 'quit' to exit.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower().strip() == 'quit':
            break
            
        in_wave, in_energy = calculate_rhythm(user_input)
        reply, out_wave, out_energy = get_rhythm_reply(user_input)
        
        print(f"  [Your Rhythm]  Wave: {in_wave} | Total Energy: {in_energy}")
        print(f"  [AI Rhythm]    Wave: {out_wave} | Total Energy: {out_energy}")
        print(f"AI: {reply}\n")

if __name__ == "__main__":
    run_chat()
