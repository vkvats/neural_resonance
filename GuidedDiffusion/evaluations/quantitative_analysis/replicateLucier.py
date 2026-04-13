
import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve
import librosa


## Match sampling rate
def load_and_match_rir(path_rir, target_sr):
    rir, sr_rir = librosa.load(path_rir, sr=None)
    if sr_rir != target_sr:
        rir = librosa.resample(rir, orig_sr=sr_rir, target_sr=target_sr)
    return rir


## simulate lucier's experiment
def simulate_lucier_classes(
    audio_path: str,
    rir_paths: list[str],
    num_iters: int,
    output_dir: str
):
    """
    Runs Lucier-style RIR convolution on an input audio file for multiple 'room' classes.
    After each iteration, saves the convolved audio to disk.

    Parameters:
    - audio_path: Path to base audio WAV file.
    - rir_paths: List of paths to RIR WAV files (one per class).
    - num_iters: Number of convolution iterations to perform.
    - output_dir: Directory where output WAVs will be saved.
    """
    # Read base audio
    sr, audio = wavfile.read(audio_path)
    # Convert to mono if needed
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    print("Main audio loaded...")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    for class_idx, rir_path in enumerate(rir_paths):
        print(f"Appling RIR {rir_path}...")
        # Read RIR
        rir_path = f"/nfs/thundurus/data/md0/NR/lucierSegments/RIR/{rir_path}_resampled.wav"
        sr_rir, rir = wavfile.read(rir_path)
        
        if sr_rir != sr:
            sr_rir = load_and_match_rir(rir_path, sr)
        rir = rir.astype(np.float32)

        # Normalize RIR to max abs = 1
        rir /= np.max(np.abs(rir))

        # Initial signal
        signal = audio.copy()
        class_dir = os.path.join(output_dir, f"class_{class_idx+1}")
        os.makedirs(class_dir, exist_ok=True)

        for it in range(1, num_iters + 1):
            # Convolve and trim to original length
            signal = fftconvolve(signal, rir, mode='full')[:len(audio)]

            # Normalize to avoid clipping
            max_val = np.max(np.abs(signal))
            if max_val > 0:
                signal_norm = signal / max_val * 0.99
            else:
                signal_norm = signal

            # Convert to int16 for saving
            signal_out = np.int16(signal_norm * np.iinfo(np.int16).max)

            # Save file
            out_path = os.path.join(class_dir, f"iter_{it}.wav")
            wavfile.write(out_path, sr, signal_out)
            print(f"Saved: {out_path}")

if __name__ == "__main__":

    simulate_lucier_classes(
        audio_path="/nfs/thundurus/data/md0/NR/lucierSegments/RIR/war_and_peace.wav",
        rir_paths=range(1,11),
        num_iters=50,
        output_dir="/nfs/thundurus/data/md0/NR/lucierSegments/IRWAP"
    )