import json
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List

app = FastAPI(title="Spoken Digits Sensor Lab Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load lightweight quantized ONNX model (~87 MB)
with open("ast_onnx_model/config.json", "r") as f:
    config = json.load(f)
ID2LABEL = {int(k): v for k, v in config["id2label"].items()}

session = ort.InferenceSession(
    "ast_onnx_model/model_quantized.onnx",
    providers=["CPUExecutionProvider"]
)

DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
DIGIT_DISPLAY = {
    "zero": "0 (Zero)", "one": "1 (One)", "two": "2 (Two)",
    "three": "3 (Three)", "four": "4 (Four)", "five": "5 (Five)",
    "six": "6 (Six)", "seven": "7 (Seven)", "eight": "8 (Eight)",
    "nine": "9 (Nine)"
}

def extract_ast_features(waveform: np.ndarray, sr: int = 16000) -> np.ndarray:
    # Pad or trim to 1024 frames (10.24s) expected by AST
    n_fft, hop_length, num_mel_bins, max_length = 400, 160, 128, 1024
    waveform = waveform - np.mean(waveform)

    # Pre-emphasis
    waveform = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])

    # Frame & Hanning window
    pad_len = max(0, n_fft - len(waveform))
    if pad_len > 0:
        waveform = np.pad(waveform, (0, pad_len))
    num_frames = 1 + (len(waveform) - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        waveform,
        shape=(num_frames, n_fft),
        strides=(waveform.strides[0] * hop_length, waveform.strides[0])
    ).copy()
    frames *= np.hanning(n_fft)

    # Power spectrum (512-point FFT)
    mag_spec = np.abs(np.fft.rfft(frames, n=512)) ** 2

    # Mel filterbank (128 bins, 20 Hz to 8000 Hz)
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mel_points = np.linspace(hz_to_mel(20), hz_to_mel(sr / 2), num_mel_bins + 2)
    bin_points = np.floor((512 + 1) * mel_to_hz(mel_points) / sr).astype(int)

    fbank = np.zeros((num_mel_bins, 257), dtype=np.float32)
    for m in range(1, num_mel_bins + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        for k in range(left, center):
            fbank[m - 1, k] = (k - left) / max(1, (center - left))
        for k in range(center, right):
            fbank[m - 1, k] = (right - k) / max(1, (right - center))

    mel_spec = np.log(np.dot(mag_spec, fbank.T) + 1e-6)

    # Pad/truncate time dimension to 1024 and normalize with AST SpeechCommands stats
    if mel_spec.shape[0] < max_length:
        mel_spec = np.pad(mel_spec, ((0, max_length - mel_spec.shape[0]), (0, 0)))
    else:
        mel_spec = mel_spec[:max_length, :]

    mel_spec = (mel_spec - (-4.2677393)) / (4.5689974 * 2.0)

    # Transpose from (1024, 128) to (128, 1024) -> [1, 128, 1024]
    return mel_spec.T[np.newaxis, :, :].astype(np.float32)

class AudioPayload(BaseModel):
    pcm_16khz: List[float]

@app.get("/")
async def serve_frontend():
    return FileResponse("index.html")

@app.get("/health")
async def health_check():
    return {"status": "ok", "runtime": "onnxruntime-int8"}

@app.post("/predict")
async def predict_digit(payload: AudioPayload):
    try:
        audio_array = np.array(payload.pcm_16khz, dtype=np.float32)
        if len(audio_array) < 800:
            raise ValueError("Audio clip is too short to classify.")

        input_values = extract_ast_features(audio_array)
        logits = session.run(None, {"input_values": input_values})[0][0]

        # Softmax over all 35 Speech Commands classes
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        digit_scores = {d: 0.0 for d in DIGITS}
        for idx, prob in enumerate(probs):
            label = ID2LABEL[idx].lower()
            if label in digit_scores:
                digit_scores[label] = float(prob)

        total_score = sum(digit_scores.values()) or 1.0
        results = [
            {
                "digit": d,
                "label": DIGIT_DISPLAY[d],
                "confidence": round((score / total_score) * 100, 2)
            }
            for d, score in digit_scores.items()
        ]
        results.sort(key=lambda x: x["confidence"], reverse=True)

        return {
            "status": "success",
            "top_prediction": results[0]["label"],
            "predictions": results
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))