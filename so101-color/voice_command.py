"""Spoken English command -> "red" / "blue".

Push-to-talk: press Enter to start speaking, Enter again to stop. The clip is transcribed offline with
faster-whisper (CPU, so the GPU stays free for the policy) and the sentence is mapped to one colour.
The wording is free; what matters is which colour is meant, including negations:

    "grab the red one"                       -> red
    "I'd like the blue block please"         -> blue
    "not the red one"                        -> blue   (only two colours, so "not red" = blue)
    "don't take blue, take red"              -> red
    "anything except the blue one"           -> red
    "red or blue?"                           -> None   (ambiguous: ask again)

Try it without the robot:
    python voice_command.py                  # speak, see transcript + colour, repeat
    python voice_command.py --text "not the red one, the other"
    python voice_command.py --selftest       # run the built-in parser cases
"""
import argparse
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

COLORS = ("red", "blue")

# Words Whisper may write for each colour (homophones / near misses included where unambiguous).
SYNONYMS = {
    "red": {"red", "reddish", "crimson", "scarlet", "maroon", "ruby", "cherry", "redd"},
    "blue": {"blue", "bluish", "blueish", "navy", "azure", "cobalt", "sapphire", "cyan", "blew", "bleu"},
}
# A cue negates colours that follow it in the same clause.
NEGATIONS = {"not", "no", "never", "dont", "don't", "doesnt", "doesn't", "isnt", "isn't", "without",
             "except", "excluding", "besides", "avoid", "skip", "leave", "ignore", "instead", "nor",
             "neither", "other", "than", "but"}
# Multi-word cues are joined into one token before parsing.
PHRASES = {
    "anything but": "except", "all but": "except", "rather than": "except", "instead of": "except",
    "other than": "except", "apart from": "except", "aside from": "except", "leave alone": "leave",
    "do not": "dont", "does not": "doesnt", "is not": "isnt", "don t": "dont",
}
# Words that end a clause, so a negation does not leak into the next part ("not red, blue").
BREAKS = {"but", "so", "then", "and", "or", "actually"}
CLAUSE_SPLIT = re.compile(r"[,.;!?]| but | actually | instead | then ")
NEG_WINDOW = 4  # a negation cue reaches at most this many words forward


def parse_color(text: str) -> tuple[str | None, str]:
    """Return (colour or None, short reason)."""
    t = " " + text.lower().replace("’", "'") + " "
    for k, v in PHRASES.items():
        t = t.replace(f" {k} ", f" {v} ")
    pos, neg = set(), set()
    for clause in CLAUSE_SPLIT.split(t):
        words = re.findall(r"[a-z']+", clause)
        neg_left = 0
        for w in words:
            if w in NEGATIONS and w not in ("but", "than", "other"):
                neg_left = NEG_WINDOW
                continue
            if w in ("other", "than"):        # "the other one than red" / "other than red"
                neg_left = NEG_WINDOW
                continue
            color = next((c for c, s in SYNONYMS.items() if w in s), None)
            if color:
                (neg if neg_left else pos).add(color)
                neg_left = 0                   # one negation covers one colour: "don't pick red pick blue"
                continue
            if neg_left:
                neg_left -= 1
                if w in BREAKS:
                    neg_left = 0
    pos -= neg if len(pos) > 1 else set()        # "not red but blue": drop the negated one
    if len(pos) == 1:
        return next(iter(pos)), f"mentioned {next(iter(pos))}" + (f", rejected {', '.join(sorted(neg))}" if neg else "")
    if not pos and len(neg) == 1:
        c = next(iter(neg))
        other = COLORS[1 - COLORS.index(c)]
        return other, f"rejected {c} -> {other}"
    if not pos and not neg:
        return None, "no colour heard"
    return None, f"ambiguous (wants {sorted(pos)}, rejects {sorted(neg)})"


class Listener:
    """Push-to-talk recorder + offline Whisper transcription."""

    def __init__(self, model: str = "small.en", device: str = "cpu", mic: str | None = None):
        from faster_whisper import WhisperModel
        t0 = time.time()
        print(f"加载语音识别模型 {model}（第一次会自动下载）...")
        self.model = WhisperModel(model, device=device, compute_type="int8" if device == "cpu" else "float16")
        self.mic = mic
        self.last_text = ""
        print(f"语音模型就绪（{time.time() - t0:.1f}s）")

    def record(self) -> Path:
        path = Path(tempfile.mkstemp(suffix=".wav")[1])
        cmd = ["parecord", "--rate=16000", "--channels=1", "--format=s16le", "--file-format=wav"]
        if self.mic:
            cmd.append(f"--device={self.mic}")
        input("按回车开始说话 ...")
        proc = subprocess.Popen(cmd + [str(path)], stderr=subprocess.DEVNULL)
        t0 = time.time()
        input("🎤 正在录音，说完按回车 ...")
        time.sleep(0.3)  # keep the tail of the last word
        proc.terminate(); proc.wait()
        print(f"录了 {time.time() - t0:.1f} 秒")
        return path

    def transcribe(self, wav: Path) -> str:
        segments, _ = self.model.transcribe(
            str(wav), language="en", beam_size=5, vad_filter=True,
            initial_prompt="Pick the red block or the blue block and put it into the tape roll.")
        return " ".join(s.text.strip() for s in segments).strip()

    def listen(self) -> tuple[str | None, str]:
        """Record once; return (colour or None, transcript)."""
        wav = self.record()
        try:
            t0 = time.time()
            text = self.transcribe(wav)
        finally:
            os.unlink(wav)
        self.last_text = text
        color, why = parse_color(text)
        print(f'听到: "{text}"  ({time.time() - t0:.1f}s)  ->  {color or "？"}  [{why}]')
        return color, text


SELFTEST = [
    ("Pick up the red block", "red"), ("grab the blue one please", "blue"),
    ("I want the red", "red"), ("blue", "blue"), ("Could you move the blue cube into the tape?", "blue"),
    ("not the red one", "blue"), ("Don't take the blue block.", "red"), ("anything but red", "blue"),
    ("not red, blue", "blue"), ("not the blue one, the red one", "red"), ("don't pick red, pick blue", "blue"),
    ("the other one, not red", "blue"), ("leave the red one alone", "blue"), ("skip blue", "red"),
    ("I'd rather have blue than red", "blue"), ("blue instead of red", "blue"), ("other than blue", "red"),
    ("take the crimson block", "red"), ("the navy one", "blue"), ("red or blue", None), ("hello robot", None),
    ("I don't want blue. Give me the red one.", "red"), ("don't pick red pick blue", "blue"),
    ("I do not want the blue block", "red"), ("please never touch the red one", "blue"), ("Actually, make it red.", "red"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", help="parse this sentence instead of listening")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--model", default="small.en", help="tiny.en / base.en / small.en / medium.en")
    p.add_argument("--mic", help="PulseAudio source name (pactl list short sources); default = system default")
    args = p.parse_args()
    if args.selftest:
        bad = 0
        for s, want in SELFTEST:
            got, why = parse_color(s)
            bad += got != want
            print(f"{'OK ' if got == want else 'BAD'} {s!r:50} -> {got} [{why}]")
        print(f"{len(SELFTEST) - bad}/{len(SELFTEST)} passed")
        return
    if args.text:
        print(parse_color(args.text))
        return
    lis = Listener(args.model, mic=args.mic)
    try:
        while True:
            lis.listen()
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
