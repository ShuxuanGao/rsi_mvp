"""Local CPU ASR for the 30-case zh review sample (2026-11-28). Run with the isolated venv:
  .venvs/asr/Scripts/python -I tools/badcase_zh_asr.py --model small [--only VIDEO_ID]  (multilingual, auto language detection)
Reads originals read-only; writes outputs/badcase_review_zh_v1/asr/<video>.json and .srt. Skips existing outputs.
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "badcase_review_zh_v1" / "asr"
VID = Path("D:/dataset/IntentBench/videos")


def srt_ts(t):
    h, r = divmod(t, 3600); m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small"); ap.add_argument("--only"); ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    from faster_whisper import WhisperModel
    OUT.mkdir(parents=True, exist_ok=True)
    sample = [json.loads(l) for l in open(ROOT / "outputs/badcase_review_zh_v1/sample_30.jsonl", encoding="utf-8")]
    vids = [s["video_id"] for s in sample if not a.only or s["video_id"] == a.only]
    t0 = time.time()
    model = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=a.threads)
    print(f"model load {time.time()-t0:.1f}s", flush=True)
    for v in vids:
        jp = OUT / (Path(v).stem + ".json")
        if jp.exists():
            continue
        t1 = time.time()
        segs, info = model.transcribe(str(VID / v), language=None, beam_size=5, vad_filter=True,
                                      vad_parameters={"min_silence_duration_ms": 400}, word_timestamps=True,
                                      condition_on_previous_text=False)
        S = [{"i": i, "start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
              "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3)} for i, s in enumerate(segs)]
        el = time.time() - t1
        rec = {"video_id": v, "asr_model": f"faster-whisper {a.model} int8 cpu", "duration_s": round(info.duration, 2), "language": info.language, "language_probability": round(info.language_probability, 3),
               "elapsed_s": round(el, 1), "segments": S, "status": "machine_transcribed_unreviewed"}
        jp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / (Path(v).stem + ".srt")).write_text(
            "".join(f"{s['i']+1}\n{srt_ts(s['start'])} --> {srt_ts(s['end'])}\n{s['text']}\n\n" for s in S), encoding="utf-8")
        print(f"{v} lang={info.language}:{info.language_probability:.2f} dur={info.duration:.1f}s segs={len(S)} elapsed={el:.1f}s", flush=True)
    print(f"total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
