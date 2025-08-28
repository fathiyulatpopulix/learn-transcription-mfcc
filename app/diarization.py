import librosa
import numpy as np
import sys
import os

ROOT_DIR = os.getcwd()


input_audio_filename = "conversation.wav"
a_voiceprint_filename = "speaker_a.wav"
b_voiceprint_filename = "speaker_b.wav"


def get_voiceprint(file_path):
    """
    Creates a 'voiceprint' for a speaker by calculating the
    average MFCC vector from an audio file.
    """
    try:
        y, sr = librosa.load(file_path)
        mfccs = librosa.feature.mfcc(y=y, sr=sr)
        average_mfccs = np.mean(mfccs, axis=1)
        return average_mfccs
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        sys.exit(1)


# --- Part 1: Create Reference Voiceprints ---
print("Creating voiceprints for Speaker A and Speaker B...")

a_voiceprint_path = os.path.join(ROOT_DIR, "input", a_voiceprint_filename)
b_voiceprint_path = os.path.join(ROOT_DIR, "input", b_voiceprint_filename)
a_voiceprint = get_voiceprint(a_voiceprint_path)
b_voiceprint = get_voiceprint(b_voiceprint_path)
print("Voiceprints created successfully.")

# --- Part 2: Analyze the Conversation ---
print("\nAnalyzing conversation...")
try:
    input_audio_path = os.path.join(ROOT_DIR, "input", input_audio_filename)
    conv_y, conv_sr = librosa.load(input_audio_path)
    conv_mfccs = librosa.feature.mfcc(y=conv_y, sr=conv_sr)

    # --- NEW: Calculate energy for Voice Activity Detection ---
    # This gives us the energy of each frame
    rms_energy = librosa.feature.rms(y=conv_y)[0]
    # Set a simple energy threshold
    silence_threshold = np.mean(rms_energy) * 0.5

except Exception as e:
    print(f"Error processing conversation.wav: {e}")
    sys.exit(1)

# --- Part 3: The Diarization Logic with VAD ---
diarization_result = ""
for frame_index in range(conv_mfccs.shape[1]):
    # --- NEW: Check for silence first ---
    if rms_energy[frame_index] < silence_threshold:
        diarization_result += "-"  # Mark as silence
        continue  # Skip to the next frame

    # If it's not silence, figure out who is speaking
    current_frame = conv_mfccs[:, frame_index]
    a_distance = np.linalg.norm(current_frame - a_voiceprint)
    b_distance = np.linalg.norm(current_frame - b_voiceprint)

    if a_distance < b_distance:
        diarization_result += "A"
    else:
        diarization_result += "B"

print("\nDiarization Result (A/B = Speaker, - = Silence):")
print(diarization_result)
