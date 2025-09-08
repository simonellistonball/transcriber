import os
import sys
import subprocess
import argparse
import tempfile
from huggingface_hub import hf_hub_download

def download_missing_model_from_huggingface(model_name: str, target_dir: str = None):
    """
    Downloads the Whisper model file from Hugging Face if it is missing in the target directory.
    Uses huggingface_hub to fetch the model.
    """
    if target_dir is None:
        target_dir = os.getcwd()
    ggml_filename = f"ggml-{model_name}.bin"
    model_path = os.path.join(target_dir, ggml_filename)
    if os.path.exists(model_path):
        print(f"Model '{ggml_filename}' already exists in '{target_dir}'.")
        return model_path
    print(f"Model '{ggml_filename}' not found in '{target_dir}'. Downloading from Hugging Face...")
    # Whisper.cpp models are hosted in 'ggerganov/whisper.cpp'
    try:
        downloaded_path = hf_hub_download(
            repo_id="ggerganov/whisper.cpp",
            filename=ggml_filename,
            cache_dir=target_dir
        )
        # Move to target_dir if needed
        if downloaded_path != model_path:
            import shutil
            shutil.move(downloaded_path, model_path)
        print(f"Downloaded model to '{model_path}'.")
        return model_path
    except Exception as e:
        print(f"Error downloading model from Hugging Face: {e}")
        return None

def run_command(command, description="Command"):
    """Executes a shell command and checks for errors."""
    print(f"Running {description}: {' '.join(command)}")
    try:
        result = subprocess.run(
            command,
            check=True, # Raise CalledProcessError if the command returns a non-zero exit code
            capture_output=True,
            text=True
        )
        # print(f"{description} STDOUT:\n{result.stdout}")
        # print(f"{description} STDERR:\n{result.stderr}")
        return True
    except FileNotFoundError:
        print(f"Error: Executable not found. Please ensure '{command[0]}' is installed and in your PATH.")
        return False
    except subprocess.CalledProcessError as e:
        print(f"Error running {description}: {e}")
        print(f"{description} STDOUT:\n{e.stdout}")
        print(f"{description} STDERR:\n{e.stderr}")
        return False

def find_whisper_cpp_model_path(model_name: str, explicit_path: str = None) -> str:
    """
    Attempts to find the .ggml model file for whisper.cpp.
    Prioritizes explicit_path, then common Homebrew locations, then current directory.
    """
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path

    # Standard .ggml file name
    ggml_filename = f"ggml-{model_name}.bin"

    # 1. Check common Homebrew installation paths
    brew_prefix = subprocess.getoutput("brew --prefix")
    if brew_prefix:
        # Check in the Cellar's bin directory (where download-ggml-model.sh puts them)
        whisper_cpp_cellar_path = os.path.join(brew_prefix, "Cellar", "whisper.cpp")
        if os.path.exists(whisper_cpp_cellar_path):
            # Find the latest version directory
            versions = sorted([d for d in os.listdir(whisper_cpp_cellar_path) if os.path.isdir(os.path.join(whisper_cpp_cellar_path, d))], reverse=True)
            if versions:
                model_path_in_cellar = os.path.join(whisper_cpp_cellar_path, versions[0], "bin", ggml_filename)
                if os.path.exists(model_path_in_cellar):
                    return model_path_in_cellar

        # Check in the default Homebrew prefix bin (less common for models, but possible)
        model_path_in_brew_bin = os.path.join(brew_prefix, "bin", ggml_filename)
        if os.path.exists(model_path_in_brew_bin):
            return model_path_in_brew_bin

    # 2. Check current working directory
    model_path_in_cwd = os.path.join(os.getcwd(), ggml_filename)
    if os.path.exists(model_path_in_cwd):
        return model_path_in_cwd

    # 3. Check a common user-downloaded location (e.g., if built from source in a project folder)
    # This assumes models might be in a 'models' subdirectory of where whisper.cpp was cloned
    # You might need to adjust this if you have a specific custom location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    potential_custom_path = os.path.join(script_dir, "whisper.cpp", "models", ggml_filename)
    if os.path.exists(potential_custom_path):
        return potential_custom_path

    return None # Model not found

def transcribe_video_with_cpp(
    video_path: str,
    whisper_executable_path: str,
    model_name: str = "small.en", # Default model name
    whisper_model_path_override: str = None, # For explicit path
    output_dir: str = ".",
    language: str = None,
    remove_temp_audio: bool = True
):
    """
    Transcribes a video file by first extracting its audio using ffmpeg
    and then transcribing using whisper.cpp.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'")
        sys.exit(1)

    # Download missing model if not present
    if whisper_model_path_override:
        resolved_model_path = whisper_model_path_override
    else:
        # Try to find, or download if missing
        resolved_model_path = find_whisper_cpp_model_path(model_name)
        if not resolved_model_path:
            # Try to download
            resolved_model_path = download_missing_model_from_huggingface(model_name)
    if not resolved_model_path or not os.path.exists(resolved_model_path):
        print(f"Error: Whisper model '{model_name}' (or explicit path '{whisper_model_path_override}') not found and could not be downloaded.")
        print("Please ensure you have downloaded the .ggml model file for whisper.cpp and it's in a discoverable location.")
        print(f"Expected file: ggml-{model_name}.bin")
        sys.exit(1)
    print(f"Using Whisper model: {resolved_model_path}")

    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    temp_audio_path = os.path.join(tempfile.gettempdir(), f"{base_name}_temp_audio.wav")

    print(f"Extracting audio from '{video_path}' to '{temp_audio_path}'...")

    # If the temp audio file already exists, delete it
    if os.path.exists(temp_audio_path):
        try:
            os.remove(temp_audio_path)
            print(f"Existing temporary audio file '{temp_audio_path}' deleted.")
        except OSError as e:
            print(f"Error deleting existing temporary audio file: {e}")

    ffmpeg_command = [
        "ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_audio_path
    ]

    if not run_command(ffmpeg_command, "FFmpeg audio extraction"):
        print("Audio extraction failed. Exiting.")
        sys.exit(1)

    if not os.path.exists(temp_audio_path):
        print(f"Error: FFmpeg did not create the temporary audio file at '{temp_audio_path}'.")
        sys.exit(1)

    print("Audio extraction complete. Starting transcription with whisper.cpp...")

    whisper_command = [
        whisper_executable_path,
        "-m", resolved_model_path,
        "-f", temp_audio_path,
        "-osrt",
        "-otxt",
        "-of", os.path.join(output_dir, base_name),
        "-pp"
    ]

    if language:
        whisper_command.extend(["-l", language])
    else:
        print("Language not specified, whisper.cpp will attempt auto-detection.")

    if not run_command(whisper_command, "whisper.cpp transcription"):
        print("Whisper.cpp transcription failed. Exiting.")
        sys.exit(1)

    print(f"Transcription complete. SRT and TXT files saved to '{output_dir}'.")
    print(f"SRT: {os.path.join(output_dir, base_name)}.srt")
    print(f"TXT: {os.path.join(output_dir, base_name)}.txt")

    if remove_temp_audio:
        try:
            os.remove(temp_audio_path)
            print(f"Temporary audio file '{temp_audio_path}' removed.")
        except OSError as e:
            print(f"Error removing temporary audio file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transcribe a video file using ffmpeg for audio extraction and whisper.cpp for transcription.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("video_path", type=str, help="Path to the input video file.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="small.en",
        choices=["tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large", "large-v1", "large-v2", "large-v3"], # Added large-v1/v2/v3
        help="Name of the Whisper model to use (e.g., 'small.en', 'large')."
    )
    parser.add_argument(
        "--whisper_model_path",
        type=str,
        default=None,
        help="Explicit path to the .ggml Whisper model file. Overrides auto-detection by model_name."
    )
    parser.add_argument(
        "--whisper_executable_path",
        type=str,
        default="whisper-cli",
        help="Path to the whisper.cpp executable (e.g., 'whisper' or '/path/to/main')."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Directory to save the output transcript files."
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language of the audio (e.g., 'en', 'fr'). If not specified, whisper.cpp auto-detects."
    )
    parser.add_argument(
        "--keep_audio",
        action="store_true",
        help="Do not remove the temporary audio file after transcription."
    )

    args = parser.parse_args()

    transcribe_video_with_cpp(
        video_path=args.video_path,
        whisper_executable_path=args.whisper_executable_path,
        model_name=args.model_name,
        whisper_model_path_override=args.whisper_model_path,
        output_dir=args.output_dir,
        language=args.language,
        remove_temp_audio=not args.keep_audio
    )

