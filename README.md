# Tvek

**How certain a Swedish speaker sounds**, per utterance and word by word. Tvek labels each utterance **certain**, **uncertain**
(hesitant, unsure, guessing, trailing off) or **no claim** (a question, a backchannel, a greeting), and gives a running curve over the
words of how uncertain the speech has sounded so far (it does not single out the uncertain word). It uses both the voice and the
words (corrected 2026-12-26; earlier versions said that it mainly listens). On Swedish dialogue sessions it has not been trained on, it separates certain from uncertain utterances at **AUC 0.82** (cross-validated by session), where text-only LLM
judgements of the same kind of utterances reached 0.62. *Tvek* is Swedish for hesitation.

**Version 1.2** (2026-11-21) ships **CertNet v7**, trained on face-to-face dialogue, radio interviews and a far-field three-party quiz
game (300 more tags by ear + weak labels); `--model v3` (Python: `CertaintyDetector(model="v3")`) gives the model of versions 1.0–1.1.

```bash
pip install "tvek @ git+https://github.com/jockegustafson/Tvek.git"
tvek interview.wav words.tsv --channel 0 -o certainty.tsv     # words of ONE speaker: TSV (word, start, end) or a Praat TextGrid
```

```
start    end      label      p_certain  p_uncertain  p_no_claim  text
```

One row per utterance (the words split at pauses of 0.8 s or more, and stretches over 40 words or 20 s at their longest pause);
`--json` adds the curve per word and the cues behind the label.

## Try it in the browser

```bash
pip install "tvek[asr] @ git+https://github.com/jockegustafson/Tvek.git"    # [asr]: word times from KB-Whisper when you have no word file
tvek-demo                                                                  # http://localhost:8767, everything runs on your machine
```

Record yourself or load a recording of one speaker (a minute or more), optionally with a word file. The page shows the spectrogram, each
utterance as a band coloured certain / uncertain / no claim (stronger colour = more confident), the running P(uncertain) and P(certain)
after every word, and a table of the utterances with their probabilities. Without a word file it gets rough word times from
KB-Whisper (about 3 GB on first use).

## Run it from Python

```python
from tvek import CertaintyDetector

det = CertaintyDetector()                                      # GPU if there is one, Apple silicon (mps), else CPU
# CertaintyDetector(model="v3") for the 1.0-1.1 model; CertaintyDetector(weights_dir=...) for a model exported by tools/export_weights.py
words = [("jag", 12.31, 12.40), ("tror", 12.40, 12.62), ...]   # (word, start s, end s) of one speaker, e.g. from a forced aligner
for u in det.score_file("interview.wav", words, channel=0):
    print(u["start"], u["end"], u["label"], u["p"], u["text"])
    # u["curve"]: [P(certain), P(uncertain), P(no claim)] after each word
```

- **One speaker per call, all their words at once.** Prosody is normalised over the speaker's utterances in the call (about 10 or more
  are needed), as a listener calibrates to a voice. For a stereo dialogue, score each channel with its own words.
- **Word times** come from a forced aligner (MFA, WhisperX, a Praat TextGrid); the words themselves matter for a few cues (hedges such
  as *kanske*, *nog*, *jag tror*, final function words and fillers). Four such word counts alone reach AUC 0.72, so check the transcript.
- **One channel per speaker** if you have it: the model also hears the 1.2 s after the last word, and in a mixed recording that may be the other
  speaker.
- The curve is causal: the value after word *i* is computed from words 1..*i* only, so it can be read while the person speaks.

## How it works

Per word, and for a TAIL token covering the 1.2 s after the last word (where "men…" or "och eh…" trail off), from the speaker's own
channel:
- **audio:** VoxRex (`KBLab/wav2vec2-large-voxrex-swedish`), layers 3, 6, 9, 12, 15, 18, averaged over the word and over its last
  100 ms, mixed by learned weights;
- **prosody:** eGeMAPS (openSMILE) per word, F0 and loudness spread, voicing, duration, lengthening, F0 slope, the pause after,
  position, and flags for function words, fillers, hedges and boosters, z-scored per speaker.

A 2-layer causal transformer turns these into the three classes at every word (three seeds averaged); the utterance label averages
the TAIL token with a small cue model (logistic regression on end cues such as a final function word, a final filler, voice trailing
past the last word, the final pitch slope). The model is **CertNet v7** of the KTH svtx toolkit (same network as v3, more data).

## Training and evaluation

- **Data:** 12,500 utterances of Swedish face-to-face dialogue (lab recordings, KTH) with soft targets from text-LLM votes, a cue model and an
  audio-LLM teacher, plus 600 utterances tagged by ear in four rounds (rounds 3–4 chosen by active learning), weighted 20×; since 1.2 also
  117 tagged radio-interview utterances and a three-party quiz game (5,423 utterances, Swedish and English, far-field): 300 tags by ear
  (weight 20) and weak labels from the dialogue structure for the rest (weight 1).
- **Evaluation:** 5-fold cross-validation by recording session, AUC certain vs uncertain on the 430 tagged certain / uncertain items:

| Model | AUC |
| --- | --- |
| text-LLM votes (Qwen, Gemma, ChatGPT), on the first 239 tags | 0.62 |
| cue model alone | 0.78 |
| CertNet (audio + prosody) | 0.81 |
| **Tvek = CertNet + cue model** | **0.83** |

(0.83 was measured with a cue model of 16 cues, two of them text-LLM votes; with the 14 shipped cues v7 has 0.82, below. Corrected 2026-12-26.)
Each tagging round added about 0.02; other audio encoders (self-supervised VoxRex, the KB-Whisper encoder, emotion dimensions) did not
improve it. (The table is v3 in its own cross-validation.)

**CertNet v7 (Tvek 1.2)**, cross-validated with one recording held out per fold (dialogue sessions, interview recordings, quiz games), AUC
certain vs uncertain, network (with the cue model):

| Model, same folds | Dialogue (430 tags) | Interviews (73) | Quiz game (238) |
| --- | --- | --- | --- |
| v3 recipe + interview tags (v6) | 0.799 (0.815) | 0.807 (0.855) | 0.696 |
| **v7 (Tvek 1.2)** | **0.817 (0.822)** | 0.793 (0.848) | 0.696 |
| v7 trained on the quiz tags only (used for the quiz game) | 0.812 (0.817) | 0.776 (0.845) | 0.721 |

**Radio interviews** (never trained on): 120 utterances tagged by ear from Swedish radio interview programmes
and a radio discussion programme, half where the model was least sure and half at random (2026-11-19):

| Interview test | Items (certain / uncertain) | AUC certain vs uncertain (95 % bootstrap interval) |
| --- | --- | --- |
| all 120 | 73 (42 / 31) | **0.85** (0.75–0.93) |
| the random half | 39 (22 / 17) | 0.91 (0.79–0.99) |

Separating certain from uncertain carries over to interviews. The three-way label is weaker (50 % correct): the model often calls an
interviewer's long, statement-like question *certain* where the listener heard *no claim* (24 of 120). **Limits:** one listener's
tags; on 15 earlier face-to-face-dialogue utterances shown again without saying so, the same listener gave the same label 8 times, so the labels
themselves are noisy, especially between *no claim* and *uncertain*. Treat single labels as estimates and look at the probabilities.

**What it is not** (reviews of December 2026, [docs/REPORT.md](docs/REPORT.md), section 6.2):
- not a hesitation detector: only 22 % of the words a listener marked as uncertain are at or next to a filler, repeat, hesitation pause or lengthened word;
- not a word label: inside uncertain utterances the curve finds the marked words at AUC 0.57 (0.5 = chance);
- not a measure of knowledge: in the quiz game, sounding unsure did not go with worse guesses;
- not tested on enough random speech: on 58 random podcast and radio clips the AUC was 0.70 (0.53–0.84, model v3), on 39 random interview clips 0.91.

## Report

[docs/REPORT.md](docs/REPORT.md): the task, related work with references, the training data, the model, all results and what
was tried, two reviews of what the scores can be used for (section 6.2), and the limitations.

## Licence

Non-commercial research use only (see `LICENSE`). Please cite this repository. Questions: Joakim Gustafson, KTH Speech, Music and
Hearing.
