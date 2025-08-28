# %%
import librosa
import os
import numpy as np
import matplotlib.pyplot as plt
import librosa.display

ROOT_DIR = os.path.dirname(os.getcwd())
DATA_DIR = "input"
OUTPUT_DIR = "output"

# Define the path to your audio file
audio_file = "p232_003.wav"

audio_filepath = os.path.join(ROOT_DIR, DATA_DIR, audio_file)

# Load the audio file
# y is the audio time series (a numpy array of the amplitude)
# sr is the sampling rate
y, sr = librosa.load(audio_filepath)

print(f"Audio time series shape: {y.shape}")
print(f"Sampling rate: {sr}")
# %%
# Generate MFCCs
# This takes the audio data and sampling rate and creates the MFCC "fingerprint"
mfccs = librosa.feature.mfcc(y=y, sr=sr)

print(f"MFCCs shape: {mfccs.shape}")
# %%
# --- Add this new block ---

# Create a figure to display the MFCCs
plt.figure(figsize=(10, 4))

# Use librosa's display function to show the MFCCs
# We'll transpose the MFCC matrix so time is on the x-axis
librosa.display.specshow(mfccs, sr=sr, x_axis="time")

# Add a color bar to see the values
plt.colorbar()

# Add a title
plt.title("MFCC")

# Make sure the plot is tight
plt.tight_layout()

# Save the plot as an image file
plt.savefig(os.path.join(ROOT_DIR, OUTPUT_DIR, "mfcc_plot.png"))

print("\nSaved the MFCC plot to mfcc_plot.png")
# %%


# Calculate the Short-Time Fourier Transform (STFT) to get the raw frequencies
stft_result = librosa.stft(y)

# Convert the amplitude to decibels (a logarithmic scale better for human ears)
spectrogram_db = librosa.amplitude_to_db(np.abs(stft_result), ref=np.max)

# --- Now, let's plot it ---
plt.figure(figsize=(10, 4))
librosa.display.specshow(spectrogram_db, sr=sr, x_axis="time", y_axis="log")
plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram")
plt.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, OUTPUT_DIR, "spectrogram_plot.png"))

print("\nSaved the Spectrogram plot to spectrogram_plot.png")
# %%
# Generate the Mel-Spectrogram
mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)

# Convert to decibels for a more intuitive view
mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)

# --- Now, let's plot it ---
plt.figure(figsize=(10, 4))
librosa.display.specshow(mel_spectrogram_db, sr=sr, x_axis="time", y_axis="mel")
plt.colorbar(format="%+2.0f dB")
plt.title("Mel-Spectrogram")
plt.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, OUTPUT_DIR, "mel_spectrogram_plot.png"))

print("\nSaved the Mel-Spectrogram plot to mel_spectrogram_plot.png")
# %%
# O and S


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

# --- Part 3: The Recognition Logic ---
print("Recognition Result:")
output_sequence = ""
# test_mfccs.shape[1] gives us the number of frames
for frame_index in range(test_mfccs.shape[1]):
    current_frame = test_mfccs[:, frame_index]

    # Calculate the distance from the current frame to our fingerprints
    s_distance = np.linalg.norm(current_frame - s_fingerprint)
    o_distance = np.linalg.norm(current_frame - o_fingerprint)

    if s_distance < o_distance:
        output_sequence += "s"
    else:
        output_sequence += "o"

print(output_sequence)
# %%
