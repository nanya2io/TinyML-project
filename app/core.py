"""Audio -> MFCC -> int8 TFLite, using the same constants and maths as the notebook."""
import json, pathlib
import numpy as np
from scipy.fft import dct
from ai_edge_litert.interpreter import Interpreter

SR, CLIP_N, FRAME, HOP, NFFT = 8000, 8000, 256, 128, 256
N_MELS, N_MFCC, FMIN, FMAX = 32, 13, 50, 1500
N_FRAMES = 1 + (CLIP_N - FRAME) // HOP
HERE = pathlib.Path(__file__).parent

def mel_filterbank():
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    mel2hz = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    hz = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    b = np.floor((NFFT + 1) * hz / SR).astype(int)
    fb = np.zeros((N_MELS, NFFT // 2 + 1), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        l, c, r = b[m - 1], b[m], b[m + 1]
        for k in range(l, c): fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r): fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb

MEL_FB = mel_filterbank()
WINDOW = np.hanning(FRAME).astype(np.float32)
DCT_MAT = dct(np.eye(N_MELS), type=2, norm="ortho", axis=0)[:N_MFCC].astype(np.float32)

def mfcc_clip(x):
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(N_FRAMES)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * WINDOW, n=NFFT, axis=1)) ** 2
    return (np.log(spec @ MEL_FB.T + 1e-6) @ DCT_MAT.T).astype(np.float32)

class Model:
    def __init__(self, folder=HERE / "model"):
        self.meta = json.loads((folder / "meta.json").read_text())
        self.it = Interpreter(model_path=str(folder / "beebuzz_int8.tflite"))
        self.it.allocate_tensors()
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]

    def p_missing(self, clip):
        peak = np.max(np.abs(clip)) + 1e-9
        if peak > 1e-4: clip = clip / peak * 0.9
        f = (mfcc_clip(clip) - np.array(self.meta["mean"], np.float32)) / np.array(self.meta["std"], np.float32)
        s, z = self.inp["quantization"]
        q = np.clip(np.round(f[None, ..., None] / s + z), -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], q)
        self.it.invoke()
        s, z = self.out["quantization"]
        return float((self.it.get_tensor(self.out["index"])[0][1].astype(np.float32) - z) * s)

    def stream(self, audio, hop_s=0.5, votes=3, threshold=None):
        """1 s window every 0.5 s, majority vote over the last 3, like the simulated firmware."""
        th = self.meta["threshold"] if threshold is None else threshold
        history, log = [], []
        for end in range(CLIP_N, len(audio) + 1, int(hop_s * SR)):
            p = self.p_missing(audio[end - CLIP_N:end].astype(np.float32))
            history = (history + [p >= th])[-votes:]
            log.append({"t": end / SR, "p": round(p, 3), "red": bool(sum(history) > len(history) / 2)})
        return log

def add_noise(x, snr_db, seed=1):
    n = np.random.RandomState(seed).randn(len(x)).astype(np.float32)
    return x + n * np.sqrt((np.mean(x ** 2) + 1e-12) / 10 ** (snr_db / 10))
