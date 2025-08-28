# MFCC Audio Processing & Speaker Diarization

A Streamlit application for audio analysis using Mel-Frequency Cepstral Coefficients (MFCC) to perform speaker diarization and voice recognition.

## Features

- **MFCC Analysis**: Extract and visualize MFCC features from audio files
- **Speaker Voiceprints**: Create unique voice fingerprints for different speakers
- **Speaker Diarization**: Identify and separate different speakers in audio recordings
- **Audio Visualization**: Generate spectrograms and MFCC plots
- **Interactive Web Interface**: Easy-to-use Streamlit interface for audio processing

## Visual Examples

### Audio Analysis Visualizations

The application generates various types of audio visualizations to help understand the MFCC analysis:

#### MFCC Features
![MFCC Plot](output/mfcc_plot.png)
*MFCC coefficients showing the cepstral features used for speaker identification*

#### Spectrogram Analysis
![Spectrogram](output/spectrogram_plot.png)
*Raw frequency spectrum analysis of the audio signal*

#### Mel-Spectrogram
![Mel-Spectrogram](output/mel_spectrogram_plot.png)
*Mel-frequency spectrogram based on human auditory perception*

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

1. **Initialize the project**:
   ```bash
   uv init
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

## Usage

### Running the Streamlit Application

Launch the interactive web application:

```bash
uv run streamlit run app/st-app.py
```

The application will open in your web browser at `http://localhost:8501`.

### Using the Application

1. **Upload Voiceprints**: 
   - Upload audio samples for Speaker A and Speaker B
   - Click "Process MFCC" for each speaker to generate their voiceprint

2. **Process Recording**:
   - Upload a conversation/recording containing the speakers
   - Click "Process Recording" to perform speaker diarization

3. **View Results**:
   - Examine MFCC plots and spectrograms
   - Review speaker diarization results
   - Check statistics for speaker segments

### Supported Audio Formats

- WAV files
- MP3 files

## Project Structure

```
learn-mfcc/
├── app/
│   ├── st-app.py           # Main Streamlit application
│   └── diarization.py      # Command-line diarization script
├── notebooks/
│   ├── main.py             # Basic MFCC analysis examples
│   └── endtoend.py         # End-to-end phoneme recognition
├── input/                  # Audio input files (gitignored except samples)
├── output/                 # Generated plots and results (gitignored)
└── pyproject.toml          # Project dependencies
```

## Dependencies

- **librosa**: Audio analysis and feature extraction
- **streamlit**: Web application framework
- **matplotlib**: Plotting and visualization
- **numpy**: Numerical computing

## About MFCC

Mel-Frequency Cepstral Coefficients (MFCC) are features used in audio processing that:

- Represent the shape of the spectral envelope
- Are based on human auditory perception
- Commonly used for speech recognition and speaker identification
- Effective for distinguishing between different speakers

The visualizations above show how audio signals are transformed through different stages:
1. **Raw Audio** → **Spectrogram**: Shows frequency content over time
2. **Spectrogram** → **Mel-Spectrogram**: Applies mel-frequency scaling (mimics human hearing)
3. **Mel-Spectrogram** → **MFCC**: Extracts cepstral coefficients for compact feature representation

## License

This project is for educational purposes to learn about audio processing and MFCC feature extraction.
