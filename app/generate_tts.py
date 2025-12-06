import uuid
import os
import gc
import torch
from TTS.api import TTS

# Global variable for model
_tts_model = None

def get_tts_model():
    """Lazy load the TTS model to avoid multiple instances"""
    global _tts_model
    if _tts_model is None:
        _tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)
    return _tts_model

def synthesize(text: str, language="hi", speaker="Claribel Dervla"):
    """
    Generate speech from text with proper error handling and cleanup
    """
    file_path = f"/tmp/{uuid.uuid4()}.wav"
    
    try:
        tts = get_tts_model()
        tts.tts_to_file(
            text=text,
            file_path=file_path,
            speaker=speaker,
            language=language
        )
        
        # Clear CUDA cache after synthesis to prevent memory buildup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return file_path
        
    except Exception as e:
        # Clean up file if it was created but synthesis failed
        if os.path.exists(file_path):
            os.remove(file_path)
        raise Exception(f"TTS synthesis failed: {str(e)}")
    
    finally:
        # Force garbage collection
        gc.collect()
