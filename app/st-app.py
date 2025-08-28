import streamlit as st
import librosa
import numpy as np
import matplotlib.pyplot as plt
import librosa.display
import tempfile
import os

st.title("MFCC Audio Processing & Speaker Diarization")
st.write(
    "Upload voiceprint audio files and recordings for MFCC analysis and transcription"
)


def get_voiceprint(audio_data, sr):
    """Creates a voiceprint by calculating average MFCC vector from audio data."""
    mfccs = librosa.feature.mfcc(y=audio_data, sr=sr)
    average_mfccs = np.mean(mfccs, axis=1)
    return average_mfccs, mfccs


def create_mfcc_plot(mfccs, sr, title):
    """Create MFCC plot and return as figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    librosa.display.specshow(mfccs, sr=sr, x_axis="time", ax=ax)
    plt.colorbar(ax.collections[0], ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    return fig


def create_spectrogram_plot(y, sr, title):
    """Create spectrogram plot and return as figure."""
    stft_result = librosa.stft(y)
    spectrogram_db = librosa.amplitude_to_db(np.abs(stft_result), ref=np.max)

    fig, ax = plt.subplots(figsize=(10, 4))
    librosa.display.specshow(spectrogram_db, sr=sr, x_axis="time", y_axis="log", ax=ax)
    plt.colorbar(ax.collections[0], ax=ax, format="%+2.0f dB")
    ax.set_title(title)
    plt.tight_layout()
    return fig


# Session state initialization
if "speaker_a_voiceprint" not in st.session_state:
    st.session_state.speaker_a_voiceprint = None
if "speaker_b_voiceprint" not in st.session_state:
    st.session_state.speaker_b_voiceprint = None

# Voiceprint Section
st.header("1. Upload Voiceprint Audio Files")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Speaker A Voiceprint")
    speaker_a_file = st.file_uploader(
        "Upload Speaker A audio", type=["wav", "mp3"], key="speaker_a"
    )

    if speaker_a_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(speaker_a_file.getvalue())
            tmp_file_path = tmp_file.name

        # Load audio
        y_a, sr_a = librosa.load(tmp_file_path)
        st.audio(speaker_a_file, format="audio/wav")

        if st.button("Process MFCC for Speaker A", key="process_a"):
            voiceprint_a, mfccs_a = get_voiceprint(y_a, sr_a)
            st.session_state.speaker_a_voiceprint = voiceprint_a

            # Display MFCC plot
            fig_mfcc = create_mfcc_plot(mfccs_a, sr_a, "Speaker A - MFCC")
            st.pyplot(fig_mfcc)

            # Display spectrogram
            fig_spec = create_spectrogram_plot(y_a, sr_a, "Speaker A - Spectrogram")
            st.pyplot(fig_spec)

            st.success("Speaker A voiceprint processed successfully!")

        # Clean up temp file
        if "tmp_file_path" in locals():
            os.unlink(tmp_file_path)

with col2:
    st.subheader("Speaker B Voiceprint")
    speaker_b_file = st.file_uploader(
        "Upload Speaker B audio", type=["wav", "mp3"], key="speaker_b"
    )

    if speaker_b_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(speaker_b_file.getvalue())
            tmp_file_path = tmp_file.name

        # Load audio
        y_b, sr_b = librosa.load(tmp_file_path)
        st.audio(speaker_b_file, format="audio/wav")

        if st.button("Process MFCC for Speaker B", key="process_b"):
            voiceprint_b, mfccs_b = get_voiceprint(y_b, sr_b)
            st.session_state.speaker_b_voiceprint = voiceprint_b

            # Display MFCC plot
            fig_mfcc = create_mfcc_plot(mfccs_b, sr_b, "Speaker B - MFCC")
            st.pyplot(fig_mfcc)

            # Display spectrogram
            fig_spec = create_spectrogram_plot(y_b, sr_b, "Speaker B - Spectrogram")
            st.pyplot(fig_spec)

            st.success("Speaker B voiceprint processed successfully!")

        # Clean up temp file
        if "tmp_file_path" in locals():
            os.unlink(tmp_file_path)

# Recording Section
st.header("2. Upload Recording for Transcription")

recording_file = st.file_uploader(
    "Upload recording audio", type=["wav", "mp3"], key="recording"
)

if recording_file is not None:
    st.audio(recording_file, format="audio/wav")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_file.write(recording_file.getvalue())
        tmp_file_path = tmp_file.name

    # Load audio
    y_recording, sr_recording = librosa.load(tmp_file_path)

    if st.button("Process Recording", key="process_recording"):
        if (
            st.session_state.speaker_a_voiceprint is None
            or st.session_state.speaker_b_voiceprint is None
        ):
            st.error("Please process both Speaker A and Speaker B voiceprints first!")
        else:
            # Display recording visualizations
            st.subheader("Recording Analysis")

            # MFCC analysis
            recording_mfccs = librosa.feature.mfcc(y=y_recording, sr=sr_recording)
            fig_rec_mfcc = create_mfcc_plot(
                recording_mfccs, sr_recording, "Recording - MFCC"
            )
            st.pyplot(fig_rec_mfcc)

            # Spectrogram
            fig_rec_spec = create_spectrogram_plot(
                y_recording, sr_recording, "Recording - Spectrogram"
            )
            st.pyplot(fig_rec_spec)

            # Voice Activity Detection
            rms_energy = librosa.feature.rms(y=y_recording)[0]
            silence_threshold = np.mean(rms_energy) * 0.5

            # Speaker Diarization
            st.subheader("Speaker Diarization Results")

            diarization_result = ""
            speaker_segments = []

            for frame_index in range(recording_mfccs.shape[1]):
                # Check for silence first
                if rms_energy[frame_index] < silence_threshold:
                    diarization_result += "-"
                    continue

                # Determine speaker
                current_frame = recording_mfccs[:, frame_index]
                a_distance = np.linalg.norm(
                    current_frame - st.session_state.speaker_a_voiceprint
                )
                b_distance = np.linalg.norm(
                    current_frame - st.session_state.speaker_b_voiceprint
                )

                if a_distance < b_distance:
                    diarization_result += "A"
                else:
                    diarization_result += "B"

            # Display results
            st.text_area(
                "Raw Diarization Output (A/B = Speaker, - = Silence):",
                value=diarization_result,
                height=100,
            )

            # Create a cleaner transcription
            def clean_transcription(sequence, min_block_size=5):
                """Clean up the diarization sequence by finding stable blocks."""
                clean_segments = []
                i = 0
                while i < len(sequence):
                    char = sequence[i]
                    if char == "-":
                        i += 1
                        continue

                    # Count consecutive occurrences
                    count = 1
                    while i + count < len(sequence) and sequence[i + count] == char:
                        count += 1

                    # Only include if block is large enough
                    if count >= min_block_size:
                        clean_segments.append(f"Speaker {char}")

                    i += count

                return clean_segments

            clean_segments = clean_transcription(diarization_result)

            st.subheader("Clean Transcription:")
            if clean_segments:
                for i, segment in enumerate(clean_segments):
                    st.write(f"{i+1}. {segment}")
            else:
                st.write("No clear speaker segments detected.")

            # Statistics
            st.subheader("Statistics:")
            total_frames = len(diarization_result)
            a_frames = diarization_result.count("A")
            b_frames = diarization_result.count("B")
            silence_frames = diarization_result.count("-")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Speaker A",
                    f"{a_frames} frames",
                    f"{a_frames/total_frames*100:.1f}%",
                )
            with col2:
                st.metric(
                    "Speaker B",
                    f"{b_frames} frames",
                    f"{b_frames/total_frames*100:.1f}%",
                )
            with col3:
                st.metric(
                    "Silence",
                    f"{silence_frames} frames",
                    f"{silence_frames/total_frames*100:.1f}%",
                )

    # Clean up temp file
    if "tmp_file_path" in locals():
        os.unlink(tmp_file_path)

# Instructions
with st.sidebar:
    st.header("Instructions")
    st.write("""
    1. **Upload Voiceprints**: Upload audio samples for Speaker A and Speaker B
    2. **Process MFCC**: Click the process button for each speaker to generate their voiceprint
    3. **Upload Recording**: Upload the conversation/recording to be analyzed
    4. **Process Recording**: Analyze the recording for speaker diarization
    
    **File Requirements:**
    - Supported formats: WAV, MP3
    - For best results, use clear audio samples for voiceprints
    - Recording should contain the speakers from the voiceprint samples
    """)

    st.header("About MFCC")
    st.write("""
    **Mel-Frequency Cepstral Coefficients (MFCC)** are features used in audio processing that:
    - Represent the shape of the spectral envelope
    - Are based on human auditory perception
    - Commonly used for speech recognition and speaker identification
    """)
