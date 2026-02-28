import os
import sys

import streamlit as st
import numpy as np
import tempfile
import wave
from streamlit_webrtc import webrtc_streamer, WebRtcMode

# Ensure the project root is on the Python path so we can import the backend package
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.speaker_model import enroll_speaker, recognize_speaker

st.title(" Live Speaker Recognition System")

# Initialize session state for audio frames
if "enroll_audio_frames" not in st.session_state:
    st.session_state.enroll_audio_frames = []
if "recognize_audio_frames" not in st.session_state:
    st.session_state.recognize_audio_frames = []

# ===============================
# Helper Functions
# ===============================

def convert_audio_frames_to_wav(audio_frames, output_path):
    """Convert audio frames from WebRTC to WAV file format."""
    if not audio_frames:
        raise ValueError("No audio frames to process")
    
    # Concatenate all frames
    audio_data = np.concatenate(audio_frames, axis=0) # shape: (frames, samples, channels) or (frames, samples)
    
    # Flatten frames and samples into a single time dimension, keeping channels separate
    if len(audio_data.shape) == 3:
        audio_data = audio_data.reshape(-1, audio_data.shape[-1]) # shape: (frames * samples, channels)
    elif len(audio_data.shape) == 2:
        audio_data = audio_data.flatten() # shape: (frames * samples)
        
    # Handle stereo to mono conversion if needed
    if len(audio_data.shape) > 1 and audio_data.shape[1] > 1:
        audio_data = np.mean(audio_data, axis=1) # shape: (frames * samples,)
    
    # Ensure audio is strictly 1D at this point
    if len(audio_data.shape) > 1:
        audio_data = audio_data.flatten()
    
    # Convert float32 (-1.0 to 1.0) to int16 (-32768 to 32767)
    if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
        # Clip values to [-1.0, 1.0] range
        audio_data = np.clip(audio_data, -1.0, 1.0)
        # Convert to int16
        audio_data = (audio_data * 32767).astype(np.int16)
    elif audio_data.dtype != np.int16:
        # If already int16 or other format, try to convert
        audio_data = audio_data.astype(np.int16)
    
    # Write WAV file
    with wave.open(output_path, 'wb') as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 16-bit (2 bytes)
        wf.setframerate(16000)  # 16kHz sample rate
        wf.writeframes(audio_data.tobytes())
    
    return output_path

# ===============================
# ENROLL SECTION
# ===============================

st.header(" Enroll Speaker")
st.markdown("Record your voice to enroll in the system. Speak clearly for 3-5 seconds.")

enroll_name = st.text_input("Speaker Name", key="enroll_name", placeholder="Enter speaker name (e.g., John Doe)")

enroll_frames_ref = st.session_state.enroll_audio_frames

def audio_callback_enroll(frame):
    """Callback to collect audio frames for enrollment."""
    try:
        audio_array = frame.to_ndarray()
        enroll_frames_ref.append(audio_array)
    except Exception as e:
        print(f"Error capturing audio: {str(e)}")
    return frame

# Show recording status
if st.session_state.enroll_audio_frames:
    frame_count = len(st.session_state.enroll_audio_frames)
    duration_estimate = frame_count * 0.02  # Rough estimate: ~20ms per frame
    st.info(f" Recording... {frame_count} frames captured (~{duration_estimate:.1f}s)")

webrtc_streamer(
    key="enroll",
    mode=WebRtcMode.SENDONLY,
    audio_receiver_size=1024,
    media_stream_constraints={"audio": True, "video": False},
    audio_frame_callback=audio_callback_enroll,
)

col1, col2 = st.columns(2)

with col1:
    if st.button("Save Enrollment", type="primary", use_container_width=True):
        if not enroll_name or enroll_name.strip() == "":
            st.error(" Please enter a speaker name before saving.")
        elif not st.session_state.enroll_audio_frames:
            st.error(" No audio recorded. Please start recording first.")
        else:
            try:
                # Check minimum duration (at least 1 second)
                min_frames = 50  # ~1 second at 20ms per frame
                if len(st.session_state.enroll_audio_frames) < min_frames:
                    st.warning(f" Recording too short. Please record at least 1-2 seconds of audio.")
                else:
                    with st.spinner("Processing audio and creating speaker profile..."):
                        # Create temporary file
                        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                        temp_file.close()
                        
                        try:
                            # Convert audio frames to WAV
                            convert_audio_frames_to_wav(st.session_state.enroll_audio_frames, temp_file.name)
                            
                            # Enroll speaker
                            msg = enroll_speaker(enroll_name.strip(), temp_file.name)
                            
                            st.success(f" {msg}")
                            
                            # Clear audio frames after successful enrollment
                            st.session_state.enroll_audio_frames = []
                            
                        finally:
                            # Clean up temporary file
                            if os.path.exists(temp_file.name):
                                try:
                                    os.unlink(temp_file.name)
                                except:
                                    pass
                                    
            except Exception as e:
                st.error(f" Error during enrollment: {str(e)}")
                st.exception(e)

with col2:
    if st.button(" Clear Recording", use_container_width=True):
        st.session_state.enroll_audio_frames = []
        st.success(" Recording cleared. You can start a new recording.")

# ===============================
# RECOGNITION SECTION
# ===============================

st.divider()
st.header(" Recognize Speaker")
st.markdown("Record your voice to identify the speaker. Speak clearly for 2-3 seconds.")

recognize_frames_ref = st.session_state.recognize_audio_frames

def audio_callback_recognize(frame):
    """Callback to collect audio frames for recognition."""
    try:
        audio_array = frame.to_ndarray()
        recognize_frames_ref.append(audio_array)
    except Exception as e:
        print(f"Error capturing audio: {str(e)}")
    return frame

# Show recording status
if st.session_state.recognize_audio_frames:
    frame_count = len(st.session_state.recognize_audio_frames)
    duration_estimate = frame_count * 0.02  # Rough estimate: ~20ms per frame
    st.info(f" Recording... {frame_count} frames captured (~{duration_estimate:.1f}s)")

webrtc_streamer(
    key="recognize",
    mode=WebRtcMode.SENDONLY,
    audio_receiver_size=1024,
    media_stream_constraints={"audio": True, "video": False},
    audio_frame_callback=audio_callback_recognize,
)

col1, col2 = st.columns(2)

with col1:
    if st.button(" Recognize Now", type="primary", use_container_width=True):
        if not st.session_state.recognize_audio_frames:
            st.error(" No audio recorded. Please start recording first.")
        else:
            try:
                # Check minimum duration
                min_frames = 50  # ~1 second at 20ms per frame
                if len(st.session_state.recognize_audio_frames) < min_frames:
                    st.warning(f" Recording too short. Please record at least 1-2 seconds of audio.")
                else:
                    with st.spinner("Processing audio and identifying speaker..."):
                        # Create temporary file
                        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                        temp_file.close()
                        
                        try:
                            # Convert audio frames to WAV
                            convert_audio_frames_to_wav(st.session_state.recognize_audio_frames, temp_file.name)
                            
                            # Recognize speaker
                            name, score = recognize_speaker(temp_file.name)
                            
                            # Display results
                            if name == "Database empty":
                                st.warning(" No speakers enrolled yet. Please enroll at least one speaker first.")
                            elif name == "Unknown":
                                st.error(f" Speaker not recognized. Similarity score: {score:.2f} (threshold: 0.65)")
                                st.info(" Tip: Make sure the speaker is enrolled and speak clearly.")
                            else:
                                st.success(f"**Speaker Identified: {name}**")
                                st.metric("Similarity Score", f"{score:.2f}", delta=f"{score*100:.1f}% match")
                                
                                # Show confidence level
                                if score >= 0.85:
                                    st.success(" High confidence match!")
                                elif score >= 0.70:
                                    st.info(" Good match")
                                else:
                                    st.warning(" Low confidence match")
                            
                            # Clear audio frames after recognition
                            st.session_state.recognize_audio_frames = []
                            
                        finally:
                            # Clean up temporary file
                            if os.path.exists(temp_file.name):
                                try:
                                    os.unlink(temp_file.name)
                                except:
                                    pass
                                    
            except Exception as e:
                st.error(f" Error during recognition: {str(e)}")
                st.exception(e)

with col2:
    if st.button(" Clear Recording", key="clear_rec", use_container_width=True):
        st.session_state.recognize_audio_frames = []
        st.success("Recording cleared. You can start a new recording.")

# ===============================
# INFO SECTION
# ===============================

st.divider()
with st.expander("--- How to use this system ---"):
    st.markdown("""
    **Enrollment:**
    1. Enter a speaker name
    2. Click "Start" on the audio widget and allow microphone access
    3. Speak clearly for 3-5 seconds
    4. Click "Save Enrollment" to save your voice profile
    
    **Recognition:**
    1. Click "Start" on the recognition audio widget
    2. Speak clearly for 2-3 seconds
    3. Click "Recognize Now" to identify the speaker
    
    **Tips:**
    - Speak in a quiet environment
    - Speak clearly and at a normal volume
    - Record at least 1-2 seconds of audio
    - The system requires a similarity score of 0.65 or higher to recognize a speaker
    """)
