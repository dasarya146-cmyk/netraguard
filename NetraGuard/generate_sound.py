"""
generate_sound.py
─────────────────────────────────────────────────────────────────────────────
Synthesizes a sharp 1-second 880 Hz alert buzzer and writes it as alarm.wav.

Technique
─────────
• Base tone   : 880 Hz sine wave (concert A5 – cuts through ambient noise)
• Bite        : amplitude modulation at 16 Hz → rapid stutter effect
• Envelope    : 5 ms linear attack + 20 ms exponential decay tail
• Shape       : full 1.000 second, mono, 16-bit PCM, 44100 Hz

Dependencies : NONE – pure Python standard library only (wave + array + math)
─────────────────────────────────────────────────────────────────────────────
"""

import array
import math
import struct
import wave
from pathlib import Path

# ── Parameters ──────────────────────────────────────────────────────────────
SAMPLE_RATE    = 44100          # Hz
DURATION       = 1.0            # seconds
FREQUENCY      = 880.0          # Hz  (A5 – sharp, attention-grabbing)
AM_FREQ        = 16.0           # Hz  amplitude-modulation rate (stutter)
AM_DEPTH       = 0.55           # 0–1 depth of the amplitude modulation
PEAK_AMPLITUDE = 32000          # 16-bit max is 32767
ATTACK_MS      = 5              # ms linear ramp-up to avoid click
DECAY_MS       = 20             # ms exponential tail at the very end
OUT_PATH       = Path(__file__).parent / "alarm.wav"


def synthesize() -> array.array:
    """Return a signed-16-bit sample array for the buzzer tone."""
    n_samples    = int(SAMPLE_RATE * DURATION)
    attack_samps = int(SAMPLE_RATE * ATTACK_MS  / 1000)
    decay_samps  = int(SAMPLE_RATE * DECAY_MS   / 1000)
    buf          = array.array("h", [0] * n_samples)

    tau    = 2.0 * math.pi
    sr     = float(SAMPLE_RATE)

    for i in range(n_samples):
        t = i / sr

        # ── Carrier: pure 880 Hz sine ─────────────────────────────────────
        carrier = math.sin(tau * FREQUENCY * t)

        # ── Amplitude modulation (stutter / buzz character) ───────────────
        am      = 1.0 - AM_DEPTH * (0.5 - 0.5 * math.sin(tau * AM_FREQ * t))

        # ── Attack envelope (linear ramp) ─────────────────────────────────
        if i < attack_samps:
            env = i / attack_samps
        # ── Decay tail (exponential) ──────────────────────────────────────
        elif i >= n_samples - decay_samps:
            remaining = n_samples - i
            env = remaining / decay_samps
        else:
            env = 1.0

        sample = carrier * am * env * PEAK_AMPLITUDE
        buf[i] = max(-32767, min(32767, int(sample)))

    return buf


def save_wav(buf: array.array, path: Path) -> None:
    """Write sample buffer as a standard mono 16-bit WAV file."""
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)           # mono
        wf.setsampwidth(2)           # 16-bit → 2 bytes per sample
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(buf.tobytes())


def main() -> None:
    print(f"[generate_sound] Synthesizing {FREQUENCY:.0f} Hz buzzer … ", end="", flush=True)
    samples = synthesize()
    save_wav(samples, OUT_PATH)
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"done.")
    print(f"[generate_sound] Saved -> {OUT_PATH}  ({size_kb:.1f} KB, "
          f"{len(samples)} samples @ {SAMPLE_RATE} Hz)")


if __name__ == "__main__":
    main()
