from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from app.generate_tts import synthesize

app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TTSRequest(BaseModel):
    text: str
    language: str = "hi"
    speaker: str = "Claribel Dervla"


def cleanup_file(file_path: str):
    """Background task to delete temporary audio file after response is sent"""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        print(f"Failed to cleanup {file_path}: {e}")


async def stream_file_over_websocket(websocket: WebSocket, file_path: str, chunk_size: int = 4096):
    """Send file contents in binary chunks over a WebSocket connection."""
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            await websocket.send_bytes(chunk)


@app.websocket("/ws/tts")
async def websocket_tts(websocket: WebSocket):
    """WebSocket endpoint to stream TTS audio in (near) realtime.

    Expected client message format (text frame containing JSON):
    {"text": "...", "language": "hi", "speaker": "Claribel Dervla"}

    Server sends:
      - JSON {"type": "start", "codec": "audio/wav", "filename": "output.wav"}
      - Binary frames with WAV data
      - JSON {"type": "end"} when streaming is finished
      - Or JSON {"type": "error", "message": "..."} on failure
    """
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            text = data.get("text", "")
            language = data.get("language", "hi")
            speaker = data.get("speaker", "Claribel Dervla")

            # Basic validation (mirrors /speak)
            if not isinstance(text, str) or not text.strip():
                await websocket.send_json({"type": "error", "message": "Text cannot be empty"})
                continue

            if len(text) > 5000:
                await websocket.send_json(
                    {"type": "error", "message": "Text too long (max 5000 characters)"}
                )
                continue

            output_file = None
            try:
                # Generate audio using the same TTS pipeline as the HTTP endpoint
                output_file = synthesize(text=text, language=language, speaker=speaker)

                # Inform client that audio streaming is about to start
                await websocket.send_json(
                    {
                        "type": "start",
                        "codec": "audio/wav",
                        "filename": "output.wav",
                    }
                )

                # Stream the file contents as binary frames
                await stream_file_over_websocket(websocket, output_file)

                # Indicate completion
                await websocket.send_json({"type": "end"})

            except Exception as e:
                await websocket.send_json(
                    {"type": "error", "message": f"TTS generation failed: {str(e)}"}
                )

            finally:
                # Ensure temporary file is removed
                if output_file and os.path.exists(output_file):
                    try:
                        os.remove(output_file)
                    except Exception:
                        pass

    except WebSocketDisconnect:
        # Client disconnected; simply exit the handler
        return


@app.post("/speak")
async def text_to_speech(data: TTSRequest, background_tasks: BackgroundTasks):
    """Generate speech from text and return audio file via HTTP."""
    try:
        # Validate text length to prevent memory issues
        if len(data.text) > 5000:
            raise HTTPException(status_code=400, detail="Text too long (max 5000 characters)")

        if not data.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        # Generate audio
        output_file = synthesize(
            text=data.text,
            language=data.language,
            speaker=data.speaker,
        )

        # Schedule cleanup after response is sent
        background_tasks.add_task(cleanup_file, output_file)

        return FileResponse(
            output_file,
            media_type="audio/wav",
            filename="output.wav",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.get("/")
def root():
    """Root endpoint with API info"""
    return {
        "name": "Coqui TTS API",
        "endpoints": {
            "/speak": "POST - Generate speech from text",
            "/health": "GET - Health check",
            "/ws/tts": "WEBSOCKET - Stream speech from text",
        },
    }
