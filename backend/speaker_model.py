# backend/speaker_model.py

import os
import json
import tempfile
import numpy as np
import torchaudio
from speechbrain.pretrained import EncoderClassifier
from pydub import AudioSegment

# ===============================
# Load ECAPA-TDNN Model (YOUR MODEL) - Lazy Loading
# ===============================

_classifier = None

def get_classifier():
    """Get or initialize the classifier (lazy loading)."""
    global _classifier
    if _classifier is None:
        try:
            _classifier = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": "cpu"}   # change to cuda if GPU
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load speaker recognition model: {str(e)}")
    return _classifier

# ===============================
# Database Path
# ===============================

DB_PATH = os.path.join(os.path.dirname(__file__), "speaker_db.json")

# ===============================
# Utility Functions
# ===============================

def convert_to_wav(input_path, output_path):
    """Convert audio file to WAV format (mono, 16kHz)."""
    try:
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_channels(1)  # Mono
        audio = audio.set_frame_rate(16000)  # 16kHz
        audio.export(output_path, format="wav")
    except Exception as e:
        raise ValueError(f"Failed to convert audio file: {str(e)}")


def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return np.dot(a, b) / (norm_a * norm_b)


def load_database():
    """Load speaker database from JSON file."""
    if os.path.exists(DB_PATH):
        try:
            with open(DB_PATH, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            # If JSON is corrupted, return empty dict
            return {}
        except Exception as e:
            raise RuntimeError(f"Failed to load database: {str(e)}")
    return {}


def save_database(db):
    """Save speaker database to JSON file."""
    try:
        with open(DB_PATH, "w") as f:
            json.dump(db, f, indent=2)
    except Exception as e:
        raise RuntimeError(f"Failed to save database: {str(e)}")


def get_enrolled_speakers():
    """Get list of enrolled speaker names."""
    db = load_database()
    return list(db.keys())


# ===============================
# Enrollment
# ===============================

def enroll_speaker(name, file_path):
    """
    Enroll a speaker with their voice sample.
    
    Args:
        name: Speaker name (string)
        file_path: Path to audio file
        
    Returns:
        Success message string
        
    Raises:
        ValueError: If enrollment fails
    """
    if not name or not name.strip():
        raise ValueError("Speaker name cannot be empty")
    
    if not os.path.exists(file_path):
        raise ValueError(f"Audio file not found: {file_path}")
    
    # Check file size (should be at least 100 bytes for minimal wav headers/data)
    file_size = os.path.getsize(file_path)
    if file_size < 100:
        raise ValueError("Audio file is too small. Please record at least 1-2 seconds of audio.")
    
    db = load_database()
    
    # Check if speaker already exists
    if name.strip() in db:
        # Update existing speaker
        action = "updated"
    else:
        action = "enrolled"
    
    try:
        # Convert to WAV if needed
        if not file_path.endswith(".wav"):
            wav_path = tempfile.mktemp(suffix=".wav")
            try:
                convert_to_wav(file_path, wav_path)
            except Exception as e:
                raise ValueError(f"Failed to convert audio: {str(e)}")
        else:
            wav_path = file_path
        
        # Load and process audio
        try:
            signal, fs = torchaudio.load(wav_path)
        except Exception as e:
            raise ValueError(f"Failed to load audio file: {str(e)}")
        
        # Check if audio is not empty
        if signal.numel() == 0:
            raise ValueError("Audio file is empty")
        
        # Generate embedding
        try:
            classifier = get_classifier()
            embedding = classifier.encode_batch(signal).squeeze().cpu().numpy()
            
            # Handle different embedding shapes
            if len(embedding.shape) > 1:
                embedding = embedding.flatten()
            
            # Normalize embedding
            embedding = embedding / np.linalg.norm(embedding)
        except Exception as e:
            raise ValueError(f"Failed to generate speaker embedding: {str(e)}")
        
        # Save to database
        db[name.strip()] = embedding.tolist()
        save_database(db)
        
        # Clean up temporary file if created
        if wav_path != file_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass
        
        return f"Speaker '{name.strip()}' {action} successfully! Voice profile saved."
        
    except Exception as e:
        # Clean up temporary file on error
        if 'wav_path' in locals() and wav_path != file_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass
        raise


# ===============================
# Recognition
# ===============================

def recognize_speaker(file_path, threshold=0.65):
    """
    Recognize a speaker from their voice sample.
    
    Args:
        file_path: Path to audio file
        threshold: Minimum similarity score (default: 0.65)
        
    Returns:
        Tuple of (speaker_name, similarity_score)
    """
    db = load_database()
    
    if not db:
        return "Database empty", 0.0
    
    if not os.path.exists(file_path):
        raise ValueError(f"Audio file not found: {file_path}")
    
    # Check file size (should be at least 100 bytes for minimal wav headers/data)
    file_size = os.path.getsize(file_path)
    if file_size < 100:
        return "Unknown", 0.0
    
    try:
        # Convert to WAV if needed
        if not file_path.endswith(".wav"):
            wav_path = tempfile.mktemp(suffix=".wav")
            try:
                convert_to_wav(file_path, wav_path)
            except Exception as e:
                raise ValueError(f"Failed to convert audio: {str(e)}")
        else:
            wav_path = file_path
        
        # Load and process audio
        try:
            signal, fs = torchaudio.load(wav_path)
        except Exception as e:
            raise ValueError(f"Failed to load audio file: {str(e)}")
        
        # Check if audio is not empty
        if signal.numel() == 0:
            return "Unknown", 0.0
        
        # Generate embedding
        try:
            classifier = get_classifier()
            embedding = classifier.encode_batch(signal).squeeze().cpu().numpy()
            
            # Handle different embedding shapes
            if len(embedding.shape) > 1:
                embedding = embedding.flatten()
            
            # Normalize embedding
            embedding = embedding / np.linalg.norm(embedding)
        except Exception as e:
            raise ValueError(f"Failed to generate speaker embedding: {str(e)}")
        
        # Find best match
        best_match = "Unknown"
        highest_score = 0.0
        
        for name, stored_embedding in db.items():
            try:
                stored_emb = np.array(stored_embedding)
                score = cosine_similarity(embedding, stored_emb)
                
                if score > highest_score:
                    highest_score = score
                    best_match = name
            except Exception as e:
                # Skip corrupted entries
                continue
        
        # Clean up temporary file if created
        if wav_path != file_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass
        
        # Apply threshold
        if highest_score < threshold:
            best_match = "Unknown"
        
        return best_match, float(highest_score)
        
    except Exception as e:
        # Clean up temporary file on error
        if 'wav_path' in locals() and wav_path != file_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass
        raise
