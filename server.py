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

# Load labels
with open("ast_onnx_model/config.json", "r") as f:
    config = json.load(f)
ID2LABEL = {int(k): v for k, v in config["id2label"].items()}

# Tune ONNX Runtime for Render's single-core free tier (avoids thread contention delay)
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    "ast_onnx_model/model_quantized.onnx",
    sess_options=sess_options,
    providers=["CPUExecutionProvider"]
)

# Precompute DSP constants once at startup instead of on every click
SR = 16000
N_FFT = 400
HOP_LENGTH = 160
NUM_MEL_BINS = 128
MAX_LENGTH = 128
HANN_WINDOW = np.hanning(N_FFT).astype(np.float32)

def _build_mel_filterbank() -> np.ndarray:
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mel_points = np.linspace(hz_to_mel(20), hz_to_mel(SR / 2), NUM_MEL_BINS + 2)
    bin_points = np.floor((512 + 1) * mel_to_hz(mel_points) / SR).astype(int)

    fbank = np.zeros((NUM_MEL_BINS, 257), dtype=np.float32)
    for m in range(1, NUM_MEL_BINS + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        for k in range(left, center):
            fbank[m - 1, k] = (k - left) / max(1, (center - left))
        for k in range(center, right):
            fbank[m - 1, k] = (right - k) / max(1, (right - center))
    return fbank.T  # Pre-transposed (257, 128) for fast matrix multiplication

FBANK_T = _build_mel_filterbank()

DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
DIGIT_DISPLAY = {
    "zero": "0 (Zero)", "one": "1 (One)", "two": "2 (Two)",
    "three": "3 (Three)", "four": "4 (Four)", "five": "5 (Five)",
    "six": "6 (Six)", "seven": "7 (Seven)", "eight": "8 (Eight)",
    "nine": "9 (Nine)"
}

def extract_ast_features(waveform: np.ndarray) -> np.ndarray:
    # Only keep the first 1.3s (20,800 samples) needed for 128 frames
    waveform = waveform[:20800]
    waveform = waveform - np.mean(waveform)
    waveform = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])

    pad_len = max(0, N_FFT - len(waveform))
    if pad_len > 0:
        waveform = np.pad(waveform, (0, pad_len))

    num_frames = 1 + (len(waveform) - N_FFT) // HOP_LENGTH
    frames = np.lib.stride_tricks.as_strided(
        waveform,
        shape=(num_frames, N_FFT),
        strides=(waveform.strides[0] * HOP_LENGTH, waveform.strides[0])
    ).copy()
    frames *= HANN_WINDOW

    mag_spec = np.abs(np.fft.rfft(frames, n=512)) ** 2
    mel_spec = np.log(np.dot(mag_spec, FBANK_T) + 1e-6)

    if mel_spec.shape[0] < MAX_LENGTH:
        mel_spec = np.pad(mel_spec, ((0, MAX_LENGTH - mel_spec.shape[0]), (0, 0)))
    else:
        mel_spec = mel_spec[:MAX_LENGTH, :]

    mel_spec = (mel_spec - (-4.2677393)) / (4.5689974 * 2.0)
    return mel_spec[np.newaxis, :, :].astype(np.float32)

class AudioPayload(BaseModel):
    pcm_16khz: List[float]

@app.api_route("/", methods=["GET", "HEAD"])
async def serve_frontend():
    return FileResponse("index.html")

@app.api_route("/health", methods=["GET", "HEAD"])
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