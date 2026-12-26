# Tvek: detecting how certain a Swedish speaker sounds

Joakim Gustafson (KTH Speech, Music and Hearing) with Claude Code. Status 2026-12-26 (section 6.2 and corrections). Model: CertNet v7 of the KTH svtx toolkit (Tvek 1.2;
Tvek 1.0–1.1 shipped CertNet v3, still available with `model="v3"`).

## Abstract

Tvek labels each utterance of a Swedish speaker as **certain**, **uncertain** or **no claim** (a question, backchannel or greeting)
and gives a running curve over the words. It listens to the voice: frozen VoxRex speech representations and eGeMAPS prosody, per word,
normalised per speaker, through a small causal transformer, averaged with a cue model on utterance-end cues. It was trained on 12,500
utterances of Swedish face-to-face dialogue with soft targets and 600 utterances tagged by ear in four rounds (two of them
chosen by active learning).
On held-out recording sessions it separates certain from uncertain utterances at **AUC 0.83** (cross-validated by session), against 0.62
for text-only LLM judgements (0.83 is CertNet v3 with a cue model that included two text-LLM votes; the shipped v7 with 14 cues has 0.82); on radio interviews, a domain it never saw, at **AUC 0.85** (random sample 0.91). The three-way label is
weaker (50 % correct on interviews), and the labels themselves are noisy: one listener repeated 8 of 15 earlier labels. Two reviews in December 2026
(section 6.2) add that much of the skill is lexical (four word counts alone reach 0.72), that the curve does not locate uncertain words, that
the score is no hesitation detector, and that the figure for random podcast and radio speech is not known.

**Version 1.2 (CertNet v7)** adds a third speech style, a three-party estimation quiz game recorded with a far-field microphone array
(Swedish and English), with 300 utterances tagged by ear and weak labels from the dialogue structure for the other 5,100 utterances. In
cross-validation with one recording held out per fold it is the best model on the face-to-face dialogue (AUC 0.817, 0.822 with the cue
model), close to the interview-trained baseline on the interviews (0.848 with the cue model against 0.855) and equal to it on the quiz
game (0.696); a variant trained on the quiz tags only is better on the quiz game (0.721; English 0.60 against 0.54) and is used there
(section 6). Nothing besides the voice helped on the quiz game: dialogue structure, cue words, laughter, facial expression, gaze aversion
and creak added to CertNet did not raise the cross-validated AUC.

## 1. The task

*Speaker certainty* here is **perceived** certainty: how sure the speaker sounds to a listener, the "feeling of another's knowing" (Brennan
& Williams, 1995), not whether they are right or how sure they feel (the two diverge; Pon-Barry & Shieber, 2011). It is judged per
utterance (a stretch of one speaker's speech between pauses of 0.8 s or more), with three classes, because many utterances make no
claim at all. A curve over the words shows where uncertainty sets in, for interactive systems that must react while the person speaks.

## 2. Related work

**Cues to uncertainty in speech.** In question answering, people who are less sure answer later, more often with fillers ("eh"), rising
intonation and hedges (Smith & Clark, 1993); listeners use exactly these cues to judge another's certainty (Brennan & Williams, 1995).
Visual cues (marked facial expressions, gaze aversion) add to the audio and are strongest with it (Swerts & Krahmer, 2005). In Swedish,
certainty is also coded by modal particles: *ju* claims shared, certain knowledge, *väl* asks for confirmation, *kanske* and *nog*
weaken a claim, and stranded function words before a pause (*och…*, *att…*) mark hesitation (see the reference list of the research
report behind this work, *Swedish Voice Uncertainty Detection*, 2026).

**Automatic detection.** Liscombe, Hirschberg & Venditti (2005) detected certainness in spoken tutorial dialogue from prosody and
lexical features; Forbes-Riley & Litman (2011) built a tutor that detects and adapts to student uncertainty in real time; Pon-Barry &
Shieber (2011) recognised uncertainty in speech with prosodic features computed separately for the target word and its context; Dral,
Heylen & op den Akker (2011) separated uncertain from neutral utterances with prosodic features alone. Text-only certainty models exist
for English scientific writing (Pei & Jurgens, 2021) and hedges, and a recent semi-supervised speech-confidence detector fused a
Whisper encoder with eGeMAPS (arXiv 2605.12387). **We found no published certainty or uncertainty detector for spoken Swedish**, and no
public Swedish data labelled for it, so no published system can be compared on our test sets; the English results above use other
labels, corpora and speakers.

**Building blocks.** VoxRex (Malmsten, Haffenden & Börjeson, 2022), a Swedish wav2vec 2.0 model trained on Swedish radio; eGeMAPS
(Eyben et al., 2016) from openSMILE (Eyben, Wöllmer & Schuller, 2010); word-level audio-text fusion after CogniAlign (GitHub
davidorp/CogniAlign); Monte Carlo dropout (Gal & Ghahramani, 2016) and BALD (Houlsby et al., 2011) to choose what to tag.

## 3. Data

| Data | What | Size | Use |
| --- | --- | --- | --- |
| face-to-face dialogue corpus | Swedish dialogue, close-talk microphones, one channel per speaker | 12,500 utterances (all speakers' utterances of 3–40 words chosen for certainty labelling) | training (soft targets) |
| Tags by ear, rounds 1–4 | one listener, certain / uncertain / no claim | 600 utterances (430 certain or uncertain) | training (weight 20) and cross-validated evaluation |
| Tags by ear, round 5 | the same listener, Swedish radio interview programmes and a radio discussion programme | 120 utterances (73 certain or uncertain) + 15 hidden repeats | test (v3); training and cross-validation (v6, v7) |
| Three-party estimation quiz game | 5 games of about 55 min, 3 players + a game master on a loudspeaker, 2013 lab recordings; 2 games Swedish, 3 English; one beam per player from a 7-microphone array (far field, other players audible) | 5,423 player utterances | weak labels (v7, weight 1) |
| Tags by ear, rounds 6–7 | the same listener, quiz game, by ear from the player's beam (+ 4 s of room context on demand), transcript hidden unless asked | 300 utterances (238 certain or uncertain: 170 uncertain) | training (weight 20) and cross-validation (v7) |

**Soft targets** for the untagged utterances mix (a) the votes of three text LLMs (Qwen 27B, Gemma 31B, ChatGPT) given the utterance
and its dialogue context, (b) a cue model (multinomial logistic regression on 14 utterance-end cues: last word a function word or a
filler, voicing that trails past the last word, silence after, duration, speech rate, end F0 slope, F0 spread, lengthening of the last
word, the soft tail's level, hedges and boosters), fitted on the training folds' tags only, and (c) in the final model, the answers of
an audio-language model fine-tuned on the tags. **Tagging rounds 3–4** were chosen by active learning: the 100 utterances where the three
seeds and their MC-dropout samples disagreed most (BALD) and the 50 where the model and the text votes disagreed most, at most 3 per
session.

## 4. Model

Per word, plus a TAIL token for the 1.2 s after the last word (cut at the speaker's next word):

- **audio:** VoxRex (`KBLab/wav2vec2-large-voxrex-swedish`) hidden layers 3, 6, 9, 12, 15, 18, averaged over the word and over its last
  100 ms, mixed by learned softmax weights, projected to 256;
- **prosody:** eGeMAPS v02 frame features averaged per word, F0 and loudness standard deviation, voiced share, duration, lengthening
  (log seconds per letter relative to the utterance), F0 slope, the pause after, position from the end, and flags for function words,
  fillers, hedges and boosters; z-scored per speaker over all the speaker's utterances, projected to 256;
- the two projections added, plus a position embedding; a 2-layer causal transformer (width 256, 4 heads; token *i* sees words up to
  *i*); a 3-way head on every token. The TAIL token gives the utterance answer, the others the curve.

Loss: cross-entropy of the TAIL token against the utterance target plus the earlier tokens towards the same target, weighted 0.3 ×
(position / n)². AdamW, learning rate 3·10⁻⁴, one-cycle schedule, 8 epochs, batch 64, dropout 0.2; three seeds averaged. The released
label averages the network's TAIL probabilities with the cue model's.

## 5. Results

**Cross-validation on the dialogue corpus** (5 folds by recording session, AUC certain vs uncertain on the tags):

| System | Tags | AUC |
| --- | --- | --- |
| text-LLM votes (Qwen, Gemma, ChatGPT) | 239 | 0.62 |
| audio-language model fine-tuned on the tags | 240 | 0.61 |
| cue model (logistic regression on 14 end cues) | 239 | 0.73 |
| CertNet v1, audio + prosody | 239 | 0.73 (0.75 with the cue model) |
| CertNet v2 | 335 | 0.76 (0.77) |
| **CertNet v3 (Tvek)** | **430** | **0.81 (0.83)** |
| cue model alone, same folds | 430 | 0.78 |

**What did not help** (same setting, all 430 tags): adding the text stream (KB-BERT with 30 s of context: 0.77); turn-end features and a
voice-activity-projection hold probability as inputs or extra targets (0.81–0.82); other audio encoders, alone or added to VoxRex:
self-supervised VoxRex 0.79, KB-Whisper-large encoder 0.80, audEERING's dimensional emotion model 0.75, VoxRex + its arousal / dominance
/ valence 0.81, VoxRex + self-supervised VoxRex 0.815, VoxRex + KB-Whisper 0.79. Each tagging round added about 0.02, the encoders
nothing: the labels limit the model.

*Corrected 2026-12-26:* the 0.83 for v3 with the cue model was measured with 16 cues, two of them text-LLM votes that the package does not
have. With the 14 shipped cues, cross-validated as in section 6: 0.815 for v6 and 0.822 for v7.

**Radio interviews** (never trained on; 120 utterances, half where the model was least sure and half at random):

| Test | Certain / uncertain | AUC (95 % bootstrap interval) |
| --- | --- | --- |
| all | 42 / 31 | **0.85** (0.75–0.93) |
| random half | 22 / 17 | **0.91** (0.79–0.99) |

| Model ↓ / listener → | certain | uncertain | no claim | can't tell |
| --- | --- | --- | --- | --- |
| certain | 30 | 13 | 24 | 2 |
| uncertain | 3 | 14 | 6 | 0 |
| no claim | 9 | 4 | 14 | 1 |

Three-way agreement is 50 %. The largest confusion is the interviewer's long, statement-like question, which the model hears as a
certain statement and the listener as no claim.

**Label reliability.** 15 earlier face-to-face-dialogue utterances were shown again among the interview items: the listener gave the same label 8
times; seven moved to *uncertain* (three from *certain*, four from *no claim*). Listener agreement on voice characteristics is modest
in general (Wiechmann et al., 2023, found novice agreement around κ = 0.2 that a short explanation did not raise), and these numbers
bound what any model can reach on such labels.

## 6. Version 1.2: CertNet v7 (2026-11-20/21)

**Why another domain.** The quiz game was designed to elicit uncertainty: three players must agree on numerical estimates (the area of
the world's 8th largest country, a year, a speed) within about three minutes and then give them to a game master. It is task-oriented,
multi-party, partly English and recorded far-field, so it tests how far a model trained on face-to-face Swedish dialogue carries over,
and it adds labelled data of a kind the dialogue corpus has little of (proposals, estimates, agreements).

**Features.** The same features as at inference (`CertNet.features`), computed on each player's own microphone-array beam; the prosody
z-scored over all of that player's utterances (as for the interviews). Utterances: a player's words (KB-Whisper with fillers for
Swedish, CrisperWhisper for English) split at pauses of 0.8 s or more.

**Tags.** Rounds 6 and 7, 150 utterances each, 30 per game, utterances of three words or more. Round 6: per game 12 the weak labels
called uncertain, 12 certain, 6 no claim, half of each where the weak-label sources disagreed most, half at random. Round 7, by active
learning on the then current model: 12 most likely certain (certain utterances are rare), 10 nearest the decision boundary, 4 where the
model and the dialogue structure or cue words disagreed, 4 at random. The listener tagged 170 of the 238 claims uncertain: in this game
even agreements and the final answers are mostly said uncertainly. The round-7 picks the model thought most likely certain were tagged
certain 30 % of the time against 13 % for the others.

**Weak labels** (for the untagged quiz utterances): a log-odds sum of hand-set contributions: game phase and position in the
discussion; proposals of a value (initial, revised, final, and whether it was the team's eventual answer), agreements, giving the answer
and its correctness (from a local LLM's reading of each round: the question, every proposal, agreements, the team's answer and the
correct answer read by the game master, converted to numbers; correct = within a factor of 10^0.1); fillers, hedges and boosters;
CertNet v6 on the Swedish games only; frown events (Py-Feat AU4); eye-tracker gaze aversion; laughter right after the utterance. Only
these hand-set weights are used as training targets: weights refitted on the tags would carry tag information across the folds.

**Cross-validation.** 5 folds: the dialogue-corpus sessions as for v3, every 5th interview recording, and one quiz game per fold, so
every number below comes from recordings the model never trained on (corrected 2026-12-26: except through one term of the weak labels, section 6.2);
3 seeds averaged; AUC certain vs uncertain on the tags.

| Configuration (same folds) | Dialogue (430) | Interviews (73) | Quiz game (238) | Quiz, Swedish | Quiz, English |
| --- | --- | --- | --- | --- | --- |
| v6: the v3 recipe + the interview tags | 0.799 (0.815) | **0.807 (0.855)** | 0.696 | 0.748 | 0.535 |
| v7_tags: + the quiz tags (weight 20) | 0.812 (0.817) | 0.776 (0.845) | **0.721** | **0.752** | **0.604** |
| **v7 = v7_weak1: + the quiz tags + the weak labels (weight 1)** | **0.817 (0.822)** | 0.793 (0.848) | 0.696 | 0.746 | 0.552 |

(In parentheses: averaged with the cue model, as Tvek outputs.) The quiz tags help on the quiz game, almost all of it on English; the
weak labels help the dialogue corpus a little and cancel the quiz gain. **Tvek 1.2 ships v7_weak1**, the best on Swedish two-person
dialogue and the closest to v6 elsewhere; v7_tags is used for the quiz game itself. A first round with 150 tags and weak labels refitted
on those tags had shown 0.73–0.74 on the quiz game: the refit leaked tag information across the folds, and with clean weak labels the
number fell to the table's.

**What did not help on the quiz game** (238 tagged claims, CertNet's out-of-fold score + one group, logistic regression cross-validated by
game; 95 % bootstrap interval of the difference): the position in the discussion +0.005 (−0.02..+0.03); creak (Knarr word detector:
the last word's score, the fillers' maximum) +0.008 (−0.02..+0.04); laughter −0.013; facial expression and gaze (AU4, brow raise,
measured gaze aversion) −0.012; the dialogue structure −0.05; everything together −0.09 (−0.15..−0.02). With the weights refitted on
the 150 first tags, the structural and lexical cues even took unexpected signs (hedges counted towards certain): in this game nearly
everything is uncertain, so cues of uncertainty separate little.

**Creak.** On all 38,482 player words (Knarr detector; 15 % scored creaky): a creaky last word and more creaky words go with
*certain* utterances (AUC 0.40–0.42 for uncertain, i.e. less creak there), as phrase-final creak marks a finished statement; creaky
fillers go with *uncertain* (0.61; Swedish 0.79 on 55 utterances). CertNet already carries most of it.

**Faces on the dialogue corpus.** On 90 tagged dialogue utterances with synced camera video (19 sessions), facial features (MediaPipe
blendshapes, Py-Feat action units, head motion; 84 features) did not help as a whole (0.50–0.62 alone, no gain with CertNet), but
eye-in-head gaze aversion during the utterance alone reached AUC 0.68–0.73, independent of CertNet (r = −0.01): CertNet + gaze aversion
0.77 against 0.69 in the same cross-validation (difference against CertNet's raw score +0.04, 95 % interval −0.04..+0.12). Promising,
not yet shown; it needs more tagged utterances with video.

## 6.1 Uncertainty and creak (2026-11-21/22)

Creak is often heard in hesitant speech, so CertNet v7 was used to choose words for a round of creak labelling by ear (the creak detector
Knarr's round 3): from face-to-face dialogue, radio interviews, the quiz game and podcasts, 236,491 scored words, sampled as the last
words of the most uncertain utterances (45), of the most certain ones (45), fillers in uncertain utterances (35), utterance-medial words of
uncertain utterances (25), random words (25) and 15 hidden repeats; at most 3 words per person. One listener labelled the 190 words on a
page with the waveform and glottal pulses, spectrogram, pitch and period plots and half-speed playback (58 creaky, 127 not, 5 unsure; the
15 repeats got the same label).

| Group | Creaky |
| --- | --- |
| fillers in uncertain utterances | 51 % |
| last word of an uncertain utterance | 33 % |
| last word of a certain utterance | 28 % |
| medial word of an uncertain utterance | 28 % |
| random word | 4 % |

Creak is far more common at utterance ends and in fillers than elsewhere, but at utterance ends CertNet's p(uncertain) does not separate
creaky from modal words (AUC 0.49): an uncertain utterance does not end in creak more often than a certain one. This agrees with section 6,
where creak scores added to CertNet did not help, and with the creak detector's later finding that creak at phrase ends is predicted by
the prosody leading into the word and by who is speaking, not by an estimated lung state (Knarr's docs/REPORT.md). Creak is therefore not
used as a certainty cue.

## 6.2 Reviews of 2026-12-22 and 2026-12-26: what the scores can and cannot be used for

Two read-only reviews of the training code, the tests and the lab's use of the model. No model was retrained; the package is still 1.2.1 and
its weights and code are unchanged. Intervals are 95 %, resampling speakers unless noted.

**How good is it?** Recomputed on the 430 dialogue tags (v7, cross-validated by session):

| Score or subset | Items | AUC certain vs uncertain |
| --- | --- | --- |
| CertNet v7, the network alone (0.822 with the 14-cue model, as Tvek outputs) | 430 | 0.817 [0.775, 0.857] |
| counts of hedges, boosters and final function words or fillers only (4 numbers) | 430 | 0.721 [0.678, 0.774] |
| the 9 acoustic cues of the cue model only | 430 | 0.613 [0.555, 0.675] |
| v7 on utterances with no filler, hedge or final function word | 135 | 0.724 |
| v7 on utterances that end in a function word | 148 | 0.895 |

- **Much of the skill is lexical.** Four word counts reach 0.72. The network adds 0.096 [0.035, 0.142] to them (paired), but without such words
  in the utterance it falls to 0.72. Statements that it "mainly listens" were too strong and are corrected.
- **The folds are by session, not by speaker.** 59 % of the 430 tags are from people who are also in the training folds, in another session. This
  does not visibly raise the score: 0.798 on people seen in training, 0.838 on unseen ones.
- **The tags are not a random sample.** Some were chosen by text and prosody rules and by active learning, so none of these figures is that of
  random dialogue.
- **Radio and podcasts: the true figure is not known.** On 174 podcast and radio clips v3 reaches 0.888, but 44 of these clips were chosen by the
  model's own score. On the 58 drawn at random (15 uncertain) it is 0.695 [0.53, 0.84]; on the random half of the interview test it was 0.91
  [0.79, 0.99] (39 clips; both intervals resample clips). Both sets are too small.
- **v7 against v6** on the dialogue tags is +0.019 [0.002, 0.036]; v7 and v7_tags cannot be told apart [−0.009, 0.019]. All of this rests on one
  set of three seeds.
- **A leak in the weak labels.** On the Swedish quiz games they include the score of CertNet v6, which was trained on all dialogue and interview tags,
  also those of the test folds. So the statement that section 6's figures come from recordings the model never trained on does not hold in full for
  v7. The gain of v7 over v7_tags, which has no weak labels, is 0.005, so the harm is small.
- **The labels.** The same listener on hidden repeats, three classes: 8 of 15 the same in the interviews (κ 0.34), 6 of 12 in podcasts (κ 0.05).
  There is no second listener.

**The curve is not a word label.** It is trained towards the label of the *utterance*, so it says how uncertain the speech has sounded so far, not that a
given word is uncertain. The listener marked the words that sounded uncertain in 191 podcast and radio clips (3,251 words, 130 speakers); inside
uncertain clips the curve finds those words at AUC 0.57, where 0.5 is chance. The marks themselves are unstable: 59 % the same on repeats (κ 0.27,
234 words).

**Word levels built on the curve: tried, and not reliable.** For speech synthesis the lab built a five-step certainty level per word, in non-public
code: a logistic regression on the curve, wording, position, prosody and turn-taking cues, fitted on the 191 clips; what the text predicts and the
speaker's mean were subtracted. It should not be copied:

- *It depends on which clips it was fitted on.* Two versions fitted on separate halves of the speakers correlate at 0.77 [0.61, 0.90], and at 0.36
  [−0.06, 0.74] for words without a curve. Of the words in the outer 7 % of the scale, 47 % and 37 % keep their level.
- *It depends on the length of the unit.* The regression was fitted on clips of at most 30 words and applied to units of up to several hundred. Among
  words with a curve, 32.6 % were called "certain" (level 5) in units of 120–299 words and 69.9 % in units of 300 or more, against 7–14 % in
  shorter ones; without a curve, 45.1 % were called "uncertain" (level 1) at 120–299 words against 3.5–4.8 % at 10–64.
- *The length fix failed its test.* Capping the length at 30 words halved the false "uncertain" extreme in units of 120 words or more (22.8 → 11.4 %), but
  the shares of the two extreme levels still differed by 4.3 and 6.9 points between unit lengths, where the rule set in advance allowed 2.
- *Fitting on dialogue only failed too.* The shares of the two extreme levels still differed by 4.7 and 7.1 points between words with and without a curve
  (allowed: 2). Agreement with the listener's marks did not improve (0.716 → 0.720 for uncertain against all other words, +0.004 [−0.004, 0.011]).
- *It mixes several things.* Before a pause it partly repeats the turn-taking cue: where that cue says hold, 34.1 % of the words are "uncertain" and 3.7 %
  "certain"; where it says yield, 10.4 % and 27.7 %.

The package is not affected by the length error: it has no word levels, and it splits utterances at 40 words or 20 s as in training. Whether the
package's own probabilities depend on utterance length within that range has not been measured.

**Not a hesitation detector.** On 334 dialogue utterances (70 speakers), three groups of cues were compared, folds by speaker: disfluency (fillers,
repeats, pauses after function words, lengthening) 0.510 [0.441, 0.575], prosody 0.622 [0.561, 0.690], wording 0.724 [0.686, 0.769], all three 0.758
[0.715, 0.800]; CertNet v7 on the same utterances 0.820 [0.771, 0.872]. The group scores are nearly uncorrelated (−0.01 to 0.26). Hesitations do point to
uncertainty when they occur (74 % of the utterances with a filler were tagged uncertain, against 58 % overall), but they are rare, and only 22 % of the
words marked uncertain are at or next to one. So a high P(uncertain) does not mean that the speaker hesitates, and a hesitation may leave it
unchanged. To find hesitations, look for them directly.

**Not a test of knowledge.** In the quiz game (15 players, 520 proposals) fillers do not go with worse guesses (AUC 0.446 [0.404, 0.484]), nor do hedges
(0.530). On the 59 proposals tagged by ear, sounding uncertain did not go with a worse guess either (0.46).

**Mixed recordings.** The TAIL token covers the 1.2 s after the last word and is cut only at the same speaker's next word. When both speakers are on one
channel it also hears the other person: in at least 7,470 of 14,775 podcast utterances checked, there was other speech in it. Its effect on the score is
not known. Use a channel per speaker where there is one.

**What would help.** More audio labelled by the model itself adds no new information. Missing are a random sample of dialogue tagged by ear, and a second
listener.

## 7. Limitations

- One listener's labels; the model learns that listener's percept, and the labels are noisy (above).
- The accuracy on random dialogue, radio or podcast speech is not known: the tags were partly chosen by rules and models, and the random samples are
  small (section 6.2). The folds are by session, so most speakers are in both training and test.
- The score rests to a large part on words (hedges, final function words, fillers), so errors in the transcript change it.
- The curve is trained on utterance labels. It does not show which word is uncertain, and neither the curve nor the label is a hesitation label.
- With two speakers on one channel, the 1.2 s after the last word may hold the other speaker.
- Trained on face-to-face dialogue (close-talk), radio interviews and a far-field quiz game; other speech styles are untested. English
  is supported only as far as the quiz game's English tags go (AUC 0.55–0.60): Tvek is a Swedish model.
- The prosody is normalised per speaker over the utterances given, so short inputs (fewer than ~10 utterances) are unreliable.
- Word times are needed; the demo's KB-Whisper word times are rough.
- Questions and statements with question function are the weakest point of the three-way label.

## 8. Reproduction

Training code and the full experiment record are in the KTH svtx repository (`research/certainty/`, TTS dialogue report sections 37,
42–44 and 44.9; technical report section 7.1). CertNet v7: `cert_gg_feats.py` (quiz-game features), `cert_net7.py cv` (the table of
section 6) and `cert_net7.py final v7_weak1`; the quiz-game data, tags, weak labels and the round extraction are in the quiz corpus
repository. The package here contains the inference code, the weights (three seeds + cue model, hash-checked; `MANIFEST.json` = v7,
`MANIFEST_certnet_v3.json` = v3) and `tools/export_weights.py`, which renames the later trainer's stream-named keys (`a.vox.*` →
`a.*`); exported v7 weights reproduce the trainer's probabilities to 1e-7.

## References

- Brennan, S. E., & Williams, M. (1995). The feeling of another's knowing: Prosody and filled pauses as cues to listeners about the
  metacognitive states of speakers. *Journal of Memory and Language*, 34(3), 383–398.
- Dral, J., Heylen, D., & op den Akker, R. (2011). Detecting uncertainty in spoken dialogues: an exploratory research for the automatic
  detection of speaker uncertainty by using prosodic markers. In *Affective Computing and Sentiment Analysis*, Springer.
  [link](https://research.utwente.nl/en/publications/detecting-uncertainty-in-spoken-dialogues-an-explorative-research/)
- Eyben, F., Wöllmer, M., & Schuller, B. (2010). openSMILE: the Munich versatile and fast open-source audio feature extractor. *ACM
  Multimedia 2010*.
- Eyben, F., et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE
  Transactions on Affective Computing*, 7(2), 190–202.
- Forbes-Riley, K., & Litman, D. (2011). Benefits and challenges of real-time uncertainty detection and adaptation in a spoken dialogue
  computer tutor. *Speech Communication*, 53(9–10).
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *ICML 2016*.
- Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011). Bayesian active learning for classification and preference learning.
  arXiv:1112.5745.
- Liscombe, J., Hirschberg, J., & Venditti, J. J. (2005). Detecting certainness in spoken tutorial dialogues. *Interspeech 2005*.
- Malmsten, M., Haffenden, C., & Börjeson, L. (2022). Hearing voices at the National Library: a speech corpus and acoustic model for the
  Swedish language. arXiv:2205.03026.
- Pei, J., & Jurgens, D. (2021). Measuring sentence-level and aspect-level (un)certainty in science communications. *EMNLP 2021*.
- Pon-Barry, H., & Shieber, S. M. (2011). Recognizing uncertainty in speech. *EURASIP Journal on Advances in Signal Processing*, 2011.
- Smith, V. L., & Clark, H. H. (1993). On the course of answering questions. *Journal of Memory and Language*, 32(1), 25–38.
- Cheong, J. H., Jolly, E., Xie, T., Byrne, S., Kenney, M., & Chang, L. J. (2023). Py-Feat: Python facial expression analysis
  toolbox. *Affective Science*, 4, 781–796.
- Wiechmann, J., Rautenberg, F., Wagner, P., & Häb-Umbach, R. (2023). Explaining voice characteristics to novice voice practitioners:
  how successful is it? *ICPhS 2023*, 4224–4228.
- Swerts, M., & Krahmer, E. (2005). Audiovisual prosody and feeling of knowing. *Journal of Memory and Language*, 53(1), 81–94.
- A semi-supervised framework for speech confidence detection (2026). arXiv:2605.12387.
  [link](https://arxiv.org/html/2605.12387v1)
- CogniAlign: [github.com/davidorp/CogniAlign](https://github.com/davidorp/CogniAlign).
