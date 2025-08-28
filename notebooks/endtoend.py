# %%
import librosa
import numpy as np
import os

ROOT_DIR = os.path.dirname(os.getcwd())
DATA_DIR = "input"


def get_mfcc_fingerprint(file_path):
    """
    Loads an audio file, calculates its MFCCs, and returns the
    average MFCC vector (the fingerprint).
    """
    y, sr = librosa.load(file_path)
    mfccs = librosa.feature.mfcc(y=y, sr=sr)
    average_mfccs = np.mean(mfccs, axis=1)
    return average_mfccs


# --- Part 1: Create Reference Fingerprints ---
s_fingerprint = get_mfcc_fingerprint(os.path.join(ROOT_DIR, DATA_DIR, "s.wav"))
o_fingerprint = get_mfcc_fingerprint(os.path.join(ROOT_DIR, DATA_DIR, "o.wav"))

# --- Part 2: Load the Test File ---
test_y, test_sr = librosa.load(os.path.join(ROOT_DIR, DATA_DIR, "so.wav"))
test_mfccs = librosa.feature.mfcc(y=test_y, sr=test_sr)

# --- Part 3: The Recognition Logic (Acoustic Model) ---
output_sequence = ""
for frame_index in range(test_mfccs.shape[1]):
    current_frame = test_mfccs[:, frame_index]
    s_distance = np.linalg.norm(current_frame - s_fingerprint)
    o_distance = np.linalg.norm(current_frame - o_fingerprint)

    if s_distance < o_distance:
        output_sequence += "s"
    else:
        output_sequence += "o"


# --- Part 4: The Language Model (Editor) ---
def simple_language_model(sequence, min_block_size=10):
    """
    Cleans up a raw phoneme sequence by finding stable blocks.
    """
    clean_phonemes = []

    # Find the first stable character
    last_stable_phoneme = None

    # Go through the sequence and find blocks of sound
    i = 0
    while i < len(sequence):
        char = sequence[i]
        # Check if we have a stable block of this character
        if i + min_block_size < len(sequence) and all(
            c == char for c in sequence[i : i + min_block_size]
        ):
            # We found a stable block
            if char != last_stable_phoneme:
                clean_phonemes.append(char)
                last_stable_phoneme = char
            # Skip to the end of this block
            i += min_block_size
        else:
            # Not a stable block, just move to the next frame
            i += 1

    return " -> ".join(clean_phonemes)


# %%
# --- Final Results ---
final_transcription = simple_language_model(output_sequence)

print("\n--- Results ---")
print(f"Raw Acoustic Model Output: {output_sequence}")
print(f"Final Transcription: {final_transcription}")
# %%
