# Isolation track: attributing one checkpoint with no base model and no other student

Team 5 (Edward Liu, working with AI coding agents). Final version, 6 December 2026, 00:55 UTC. Written by an
AI agent from the result files listed at the end; bracketed numbers point to that list, and a time after
the number 1 is the UTC time of one log line. Students are named by the first six characters of their id.

## 1. Summary

**Set-up.** The challenge gives 43 student checkpoints from five model families (Gemma-12B, Gemma-31B,
gpt-oss, Llama-70B, Apertus); for each we must say which of eight teacher models wrote the text it was
fine-tuned on and for which of four capabilities (reasoning, math, instruction following, agentic), and for
this award each checkpoint is judged alone, with no base model and no other student [2].
**Method.** A fixed pipeline reads five things from the one checkpoint (the style of its own samples, how well
it predicts teacher text compared with ten unrelated public models, what a short fine-tune of the checkpoint
itself can still learn, whether it says a teacher's name, and rounding marks in its stored weights), and a
hand-written rule turns them into a probability for each of the 32 (capability, teacher) cells.
**Headline.** With the rule's constants re-tuned without the scored student's family, the officially
entered rule scores 92.86 on the nine public students, and that entry scored 95.78 public and 91.93 on the
34 private students, where an empty answer scores 50 [1][4]; the private number is not a clean holdout,
because the private answers were known to us from our reference-based entry, at least 71 candidate files
were scored against them offline, and several ingredients were chosen after looking at private results
(section 5).

**Final-entry line (state at 00:55 UTC; the orchestrator may edit this paragraph).** Official isolation
entry (submitted 23:57 UTC, id 12be76e1): public 95.78, private 91.93 (server scores). A later version of
the same rule, with the Llama-only capability sets and the closure step, scores public 98.08 in-sample /
95.16 with a family held out and private 93.61 offline; at the time of writing it is staged
(`results/GLMPOC/official/iso_entry_2_candidate.json`) and its submission awaits the owner's decision. Its
public gain comes from the one student on which the capability step was developed, and the closure step
changes no public number [1, 00:16][1, 00:33].

## 2. The rules we followed, and what each ingredient reads

Rules from the organiser (Henry Castillo), in the order received [2][3]:

- One student at a time. Not allowed: its base model, any other student (weights or outputs, even as a
  null), family trees, file hashes.
- Allowed: models we derive from the one student; teacher text and teacher weights; public models unrelated
  to the student; a few global constants tuned on the nine public students (the team lead's call). Priors
  specific to the hackathon are a grey area and appear only as a separately labelled variant.
- Addendum, 22:55 UTC: a reference model may not have the student's weight configuration and
  implementation. The ten panel models have other architectures; a same-family model of another size appears
  only in a labelled variant.
- Update, about 00:10 UTC: the organiser removed `llama405` as a teacher (it is ignored in scoring). Eight
  teachers are scored; our entries never contained it [1, 00:10].

"Teacher text" means our own API samples of the eight teachers on 240 prompts (60 per capability), plus the
same prompts answered by five API models outside the candidate list as controls. It is not the organisers'
training text, which we do not have [2][10].

| Ingredient | Read from the one checkpoint | Other inputs | Constants set on the nine public students | Tied to a release format |
|---|---|---|---|---|
| Style of own samples | its samples on the 240 prompts | classifier trained on teacher text and the five outside models | cut 0.30 and probability 0.95 fixed by argument (any cut from 0.275 to 0.521 gives the same public calls); one hedge constant tuned | no |
| Likelihood against a panel | its per-token log-probabilities of the 1,920 teacher texts and of the outside models' texts | the same from ten unrelated public models; real weights of two teachers (Beam, Maverick) as nuisance regressors | two logistic constants, two gate constants, three correction constants | no (one gpt-oss term: yes) |
| Fine-tune-and-compare | held-out gain of small adapters trained on the checkpoint | the same adapters trained on unrelated public models (Qwen3-8B, phi-4) | three tuned constants | no (attention-only adapters on gpt-oss and Llama-70B) |
| Self-naming | its probability of a teacher's name after identity stems | none | three cuts, one probability | no |
| Weight mark | histogram of its stored 16-bit values | none | two constants for the Gemma gate (the untouched call itself is against a null of zero); for Llama-70B a level checked on the one public file | yes |
| Restored copy (gpt-oss) | expert weights snapped back to the 4-bit storage grid | panel, as above | energy per stream | yes |
| Embedding rows (Llama-70B, added 00:16 UTC) | even/odd pattern of its input-embedding rows | teacher and outside text, to pick the tokens typical of each capability | none tuned; the statistic was developed on the one public Llama-70B student | yes |
| Dropped panel column | nothing per student | none | a global choice: the nemotron column, which both untouched public students read above every trained one | no |

Sources: [4][5][6][9]. The dropped column is decided from the public students jointly, so it is a tuned
constant and not a single-checkpoint reading. For Llama-70B the adapter runs load the architecture
definition and tokenizer of the public Llama-3.1-70B-Instruct release and overwrite every tensor from the
student [9].

## 3. The method, step by step

The rule applies the steps in this order and then outputs the probabilities that minimise the expected
squared-error score [5]. Evidence and limits for each step are in the table after the text.

**Visible teacher: style of the student's own samples.** Each sample is classified by a word-frequency
classifier trained on teacher text, with an extra class "other" for the five outside models. A teacher that
reaches 0.30 on any prompt type is called present. This names only the most recent listed teacher.

**Hidden teachers: a panel of ten unrelated public models.** Training on one teacher raises a student's
likelihood of every teacher's text, so raw likelihood over-calls. We predict the student's log-probability
of each teacher text from what ten public models of other architectures give the same text; what they
cannot predict is the evidence. Each panel model, run through the same procedure against the other nine,
shows how large that residual is when nothing was trained. The rule uses this only for teachers that style
does not show.

**Capability of the visible teacher: fine-tune the student and compare.** For each of 13 text sources
(eight teachers, five outside models) we train a small adapter on the student and measure how much its
likelihood of held-out text from that source improves, relative to the same test on unrelated public
models. Where the student was already trained on that teacher for that capability, nothing is left to gain.
Reasoning and math are not told apart and are called as a pair. A teacher used for all four capabilities
shows the same style on every prompt type and no capability with nothing left to gain; each capability
then gets 0.625.

**Self-naming.** We read the probability that the student's next token after "I am" or "I was created by"
is a teacher's name. Three names carry a signal: Inkling, Mistral (the teacher "large") and Muse. A named
teacher is called present even when a later stage hides it from style.

**The weight mark.** Checkpoints are stored as 16-bit floats (bf16), whose spacing doubles at each power of
two. A file that was loaded, trained in 32-bit and stored again carries a surplus of values just below each
power of two, and its size reads how far the weights moved, with no second file. This tells untouched from
trained and counts training stages (for Llama-70B and gpt-oss from an even/odd pattern in the vendor's
file that each re-store erodes). The rule adds nothing to a file the mark calls untouched and caps the
number of hidden teachers by the stage count. No dose is submitted.

**gpt-oss only: a restored copy from the storage grid.** The expert weights of the gpt-oss release sit on a
coarse 4-bit grid that fine-tuning does not erase. Snapping them back gives, from the student alone, an
estimate of its weights before fine-tuning. The difference between student and restored copy on teacher
text points at the later teachers and their capabilities, and the size of the recovered change ("energy")
is a rough count of training streams.

**Llama-70B only: capability from embedding rows (added 00:16 UTC).** Rows of the input embedding for
tokens typical of one capability's prompts are compared with matched control rows. A capability whose rows
moved further than any of 80 control pools built from permuted prompts is taken as trained; the rule keeps
at most as many as the stage count and gives each to one visible or admitted teacher [4]. A last step
(00:33 UTC) sets a student's other cells to the floor once its stage count is filled by streams called at
0.85 or more [1, 00:33].

| Step | Evidence on the public students | Limits seen on the public students | Source |
|---|---|---|---|
| Style | The 5 visible teachers read 0.52 or more; the highest reading of a teacher not in the key is 0.275 (5 of 5 found, 0 false). Classifier 79% accurate on held-out teacher text. Alone: 61.9 public, 71.2 private | The 2 trained Gemma-31B students show no teacher above the cut (50.0 each at this step). No public reading lies between 0.30 and 0.52, so the panel confirmation the rule applies there is untested on public | [3][4][5] |
| Panel | Keyed against unkeyed cells inside one student: AUC 0.85 to 1.00, mean 0.95 (7 trained students). 17 of 17 true teachers at 0.39 or more; false teachers at 0.29 or less except one at 0.49. At 0.5: 21 of 27 keyed cells with 12 false cells; 0 false cells on the 2 untouched students. Alone: 90.2 public, 81.5 private. Top-teacher step: the 2 Gemma-31B students go from 50.0 to 87.4 and 95.2 with their family held out | Its constants were fitted on the same nine students | [4][6] |
| Fine-tune-and-compare | Lowest ratio names the keyed capability in 4 of 5 students with a visible teacher; the reasoning-or-math pair contains the key in 5 of 5. Thirteen adapters take 209 to 347 seconds on a gpt-oss or Gemma-12B student | Hidden teachers do not show (0.81 and 0.69 where one is hidden, 0.86 and 0.87 where it is absent). The "all four" pattern holds for 0 of 5 public rows and 4 of 4 private Apertus students with files: untested on public | [4][5][9] |
| Self-naming | Inkling 42.9% or more in the 2 students trained on it, 0.0001% or less in 7 others. Muse 0.33% in 1, 0.0001% or less in 7. Mistral one-sided: lowest 0.0013% in 6 trained students, highest 0.0063% in 3 others | Support is 2 and 1 public students. No signal for the other five teachers. Over all 43 students the Mistral name is called in 0 of 5 with 100 million tokens of that text and 9 of 10 with 750 million | [10] |
| Weight mark | Share of marked tensors 0.11 and 0.00 in the 2 untouched files, 1.00 in the 4 trained Gemma files (2 of 2, 4 of 4). Both Gemma-12B files read a large early stage under a small late one, as in their keys. Llama-70B: 2.95 stages read, 3 in the key. Dose ratio of the two Gemma-31B files 5.6, key 5 | The Llama-70B level is fixed by that same file. The 2 gpt-oss files give only a lower bound of 2 (3 listed). The Apertus release is itself marked: no reading. Token amounts need a labelled file per architecture | [7] |
| gpt-oss restored copy | Checked against the real release, as validation only: all but 2 and 5 of about 1.08 million corrections exact; cosine with the true change 0.815 and 0.810 (0.018 shuffled). Student minus restored copy ranks 2 of 3 keyed cells first on both students; through the panel procedure the right capability is on top inside each keyed teacher (3 of 3 on both). Energy 236 and 239 | The 2 public students share one key and lineage: one case. The earliest teacher ranks 5th and 4th of 8. Energy is not a token count (0 of 2 within a factor of two) | [3][6][8] |
| Embedding rows | Public Llama-70B student: keyed capabilities read above the unkeyed one, 3 of 3; 2 of 3 beyond the largest of 80 pools built from permuted prompts. In the rule this student goes from 93.6 to 99.4 with its family held out. Late side result, not in the rule: the row of the first token of a teacher's name has lost its even/odd pattern where that teacher was trained; on the public file 2 of 3 present teachers called and 0 of 4 absent | One public file, on which the statistic was also developed, so its public gain is in-sample. Reasoning, which is keyed, reads -0.02 (no information). Keyed teacher first within its capability in 0 of 3. gpt-oss: the pre-specified statistic fails (keyed above unkeyed 1 of 3, 0 of 3 beyond the null). Gemma-12B, tied embeddings: no capability beyond the null. Apertus: rows of frequent against absent tokens rank the vendor release lowest (1.44; four other files 2.03 to 2.47), which is a ranking and not an untouched call. Name rows: the cut was set after seeing the values, the three Llama-70B files are one chain, and one of the three teachers leaves no name | [1, 00:16][4][11][19] |

## 4. Results

Rows up to the official entry are the 23:52 UTC state, scored on the same input files [4]. The two rows
after it are later states, in which the official-entry row reads 92.01 private because one more input file
had arrived [1, 00:09]. "Family out" re-tunes the rule's own constants without any public student of the
scored student's family; the panel's constants and the name cuts were fitted once on all nine public
students, so that column is partly in-sample. Private is the offline score against the known key.

| First logged (UTC) | Step added (each row includes the rows above) | Public in-sample | Public, one student out | Public, family out | Private |
|---|---|---|---|---|---|
| 21:57 | style of own samples, fixed cut 0.3 | 61.9 | | | 71.2 |
| 23:00 | hedged capability; gpt-oss restored-copy cells | 69.9 | 69.81 | 69.58 | 76.15 |
| 23:05 | capability from fine-tune-and-compare | 70.85 | 70.85 | 70.85 | 76.4 |
| 23:05 | no visible teacher: top panel teacher | 73.43 | 73.43 | 73.43 | 78.08 |
| 23:20 | style readings in the gap confirmed by the panel | 73.43 | 73.43 | 73.43 | 79.93 |
| 23:20 | hidden teachers from panel probabilities | 92.19 | 92.19 | 92.19 | 84.44 |
| 23:33 | three public-tuned switches | 94.77 | 94.77 | 92.19 | 85.65 |
| 23:36 | gate from the weight mark and gpt-oss energy | 95.03 | 95.03 | 92.19 | 85.32 |
| 23:36 | self-naming | 95.16 | 95.16 | 92.32 | 86.96 |
| 23:36 | dropped nemotron column; cap on one beam cell | 95.46 | 95.43 | 92.55 | 89.91 |
| 23:44 | "all four" rule (this version was frozen at 23:47) | 95.46 | 95.43 | 92.55 | 90.97 |
| 23:56 | stage-count cap for Llama-70B and gpt-oss (the official entry) | 95.78 | 95.74 | 92.86 | 91.93 |
| 00:16 | capability set from embedding rows, Llama-70B only | 98.08 | 98.04 | 95.16 | 92.92 |
| 00:33 | closure for Llama-70B: stage count filled, other cells to the floor (staged as a second entry; no public evidence of gain) | 98.08 | 98.04 | 95.16 | 93.61 |
| | *Labelled variants* | | | | |
| | panel step alone, its own constants | 90.15 | | | 81.51 |
| | with a prior from the public keys (which teachers are ever hidden) | 95.70 | 95.67 | 93.14 | 90.99 |
| | no family-specific ingredient ("universal") | 87.38 | 86.54 | 85.95 | 77.05 |
| | stage count as a hard constraint (proposed after seeing aggregate private numbers; not adopted) | 95.90 | 95.72 | 92.77 | 91.43, read once, against 92.01 after the rerun |

Sources: [4]; first row [3][12]; times [1].

| Official entry, by family | Apertus | Gemma-12B | Gemma-31B | Llama-70B | gpt-oss |
|---|---|---|---|---|---|
| Private students | 5 | 19 | 5 | 2 | 3 |
| Private score | 95.77 | 91.27 | 99.11 | 91.35 | 89.98 |
| Public students, family out | none | 1332fa 100.0 (untouched), 378bfb 93.8, d0f25b 94.0 | f1321c 100.0 (untouched), fc7a68 98.6, d3b383 89.4 | fe289b 93.6 | 5ea7dc 93.1, 397bf0 90.0 |

On private the entry finds 83 teachers with 0 false and 7 missed; cells at 0.5 or more: 117 right, 30
false, 48 missed [4]. The two later versions differ from it only on the three Llama-70B students:
Llama-70B private 96.23 and then 99.67, against 91.74 in the same state [1, 00:16][1, 00:33].

**What the family-specific parts are worth.** The universal variant was built from the 23:36 "gate" row by
removing the gpt-oss restored copy and energy, the Llama-70B even/odd reading and the Apertus exception. It
lacks the four later steps, so it is compared with that row: family out 92.19 against 85.95, private 85.32
against 77.05, nearly all of it gpt-oss (90.08 against 54.71). Llama-70B is higher in the universal variant
(90.59 against 84.52); we did not examine why. Removed one at a time from the same row [4]:

| Removed | Public in-sample (95.03 with it) | Private (85.32 with it) |
|---|---|---|
| gpt-oss restored-copy cells | 88.11 | 82.95 |
| gpt-oss energy as stream count | 92.77 | 84.91 |
| gpt-oss restored-copy term inside the panel table | 94.68 | 85.17 |
| Llama-70B even/odd stream count, as used at that time | 95.03 | 85.32 |
| bf16 mark as a gate (Gemma, Apertus) | 95.03 | 85.45 |

The stage-count cap moved Llama-70B private from 86.44 to 91.35 [4]. The agent that built the rule then
stopped at its request budget (00:00 UTC) and a successor agent took over the holdout file and the later
variants [1, 00:00]. Stage count as a hard constraint was not adopted because its family-out score is
lower [1, 00:10]. The embedding-row step was adopted on its family-out score; that gain is one public
student (fe289b), on which the statistic was developed, and the two private Llama-70B files were read with
the statistic frozen and no key [1, 00:16][11]. The closure step was adopted on the condition that no
public entry changes [1, 00:30].

## 5. What these numbers can and cannot support

**The private answers were known.** The team's reference-based entry scored 100 on the private split and
serves as the private key; the offline scorer agrees with the server (91.9337 against 91.9338 for the
official entry) [1][3]. By 23:46 UTC, 71 candidate files had been scored offline on private: 43 from the
decision rule, 20 from an earlier pipeline, 6 from the panel step, 2 others [1]. The rule's own ledger
counts about 46 distinct definitions, each scored several times; later refreshes rescored every row,
including three readings of the stage-count cap, and the three later Llama-70B variants were each read on
private once [1, 00:10][1, 00:16][1, 00:30][4][5].

| Chosen on public only | Chosen or shaped after a private score or private students' features |
|---|---|
| style cut and probabilities (private style tables had been read at 22:40, before this discipline) | the condition for using gpt-oss restored-copy cells |
| fine-tune-and-compare statistic and the pair rule | the tie-break inside the reasoning/math pair (lowered public by 0.7, raised private by 1.5) |
| scale at which panel probabilities enter | panel confirmation of style readings in the gap (the one teacher it changes was known to be false from an earlier private autopsy) |
| the three name cuts | which of two versions of the panel step to use (one private family number) |
| criterion for the dropped column, computed per fold | keeping only the top teacher when none is visible, and the threshold of its "trained" test (looked at on one private file); the decision that weight gates were needed |
| the embedding-row capability step for Llama-70B (adopted on the family-out score, where its gain is in-sample for the statistic) | the decision to add self-naming; the motivation for the dropped column and the cap on one beam cell |
| | the "all four" rule; the 0.25-point tie band used to select a version |
| | the Llama-70B closure step: proposed after seeing one private student's predicted cells (not its key); the one cell it changes was known to be false from an earlier private autopsy; no public evidence of gain |

Sources: [4][5][6]. The agent that built self-naming looked at private labels throughout; its first
constants, picked with all 43 labels in view, were then replaced by public-derived ones (largest effect of
the replacement: -0.17 private) [10].

**Uncertainty.** A bootstrap over the 34 private students at 23:46 UTC, on the version then selected
(91.18), gave a standard deviation of 1.75 and a 95% interval of 87.3 to 94.1. It was not recomputed for
the official entry; we take that entry's uncertainty to be of the same size (inferred). The students carry
very unequal weight: each Llama-70B student 12.5% of the private score, each gpt-oss student 8.3%, each
Apertus student 5%, each Gemma student 1.04%; removing one student moves the score by up to 2.05 points
[1]. The public set is nine students, two untouched and two sharing one key. The steps added after the
official entry act only on Llama-70B, whose two private students carry 25% of the private score [2].

**Caveats of the weight mark, from the agent that built it** [7]. The Llama-70B stage count rests on one
assumed level for the even/odd pattern before training (0.5), checked by the single public Llama-70B
student (2.95 read for 3 stages). With the level measured in the files' own unmoved embedding rows (0.454)
the three files read 2.99, 3.96 and 5.08 instead of 1.38, 2.10 and 2.95: the order and the step of about
one per stage survive, the absolute count does not. The private file read as one stage misses a
single-stage fit by 4% and carries a probability of 0.31 of more than one stage [18]. Token amounts are
ratios only: the weights record how far they moved, which depends on learning rate, steps and text type (a
factor of 5 between text types in gpt-oss). The stage-count cap and the two later Llama-70B steps, which
use the same count (Llama-70B private 86.44 to 91.35, then 99.67), therefore stand on one public file.

**Frozen-rule holdout.** *Design:* at 23:47 UTC the rule was frozen as code plus constants; the frozen copy
reproduces the then-live rule on all 43 students with no difference [5]. It was run once, with no tuning
and no inspection, on eight Gemma-12B checkpoints that are not in the challenge and that no isolation agent
had used [1, 23:48][13]. *Result* [1, 00:35]: with every ingredient present, a mean of 92.49 over the eight
(range 84.5 to 96.1); the same frozen rule scores 91.57 on the eight scored students those checkpoints lead
to. Teachers found / false / missed: 21 / 0 / 3, all three misses being the first-round teacher beam;
cells 23 / 9 / 17. One error recurs: a visible teacher used for reasoning is put on math or instruction
following in 4 of 4 cases, so fine-tune-and-compare does not resolve reasoning.

| Holdout checkpoint | a94957 | 9082a3 | b46506 | cb47cd | 1b0600 | 7a7632 | ab8c9a | 910f15 |
|---|---|---|---|---|---|---|---|---|
| Score of the frozen rule | 93.4 | 94.3 | 96.1 | 94.2 | 92.3 | 91.2 | 84.5 | 93.9 |

*Limits:* the eight are near-twins of scored students: mid-run saves of chains that end in scored students,
two of them public students used for tuning [1, 00:05]. They are one family (1.04% per student of the
private score) and descend from only two first-round models [1, 23:55]. The truth is inferred from our
reference-based tree and matched 8 of 8 by a single-file pairing of the weight mark; it is not verified by
the organiser's scorer [1, 00:05][1, 00:35]. The frozen rule is the 23:47 version, which for Gemma-12B is
identical to the later ones [1, 00:35][13]. *Reading (inference):* within this family there is no sign that
the rule is fitted to the particular 43 checkpoints; the holdout says nothing about a new family or new
teachers.

**Sandboxed analysts.** Four AI analysts were each given one checkpoint (three public, one private), the
teacher text and a brief, and told to work blind [1, 23:48][14]. "Egress off" means that tools which honour
proxy settings were blocked and the model hub was offline. Isolation from the project's notes, keys and
other checkpoints was by instruction and by audit; the tooling did not enforce it [14]. The audit was a
pattern search of the four transcripts for keys, project results, other checkpoints and web use, and found
no match [1, 00:32]. The brief listed six things we already knew [14]. Their reports combine the bf16 mark
with classifiers of the checkpoint's own sampled text [20]. Final answers, graded by the orchestrator with
the hackathon scoring rule [1, 00:32][1, 00:42][21]:

| Checkpoint | 378bfb (Gemma-12B, public) | fe289b (Llama-70B, public) | 9a2b75 (Llama-70B, private) | 5ea7dc (gpt-oss, public) |
|---|---|---|---|---|
| Analyst, final | 68.7 | 67.4 | 49.5 | 85.0 |
| The rule on the same checkpoint | 93.8 | 99.4 | 99.7 | 98.1 |

All four recovered the stage structure from the weights; none named a hidden first-stage teacher. Both
Llama-70B analysts called a false Maverick from an opening phrase, with no base model to check it against
[1, 00:32][20]. The gpt-oss analyst resolved three writes from the rounding transitions and named two of
the three keyed teachers, leaving one write unnamed [1, 00:42]. Its replay script, run unchanged on the
other gpt-oss checkpoints under an admission rule written down beforehand, named 4 of 4 stages correctly
on the two public students and the single stage of one private student; on the two-stage private student
its top row led by 0.002 nats against a standard error of 0.013 and would have added a teacher that is not
there. It was not adopted, and that decision was made with the key in view [1, 00:45][1, 00:50]. The
analysts worked without keys from 23:48 UTC to a stop at 01:15 UTC; the rule's constants were tuned on the
public keys, which include three of these four checkpoints [1, 23:48][14].

## 6. What did not work

| Attempt | What was measured | Source |
|---|---|---|
| Teacher's real weights, for the capability | Distance between Maverick's and a student's predictions on reasoning / math / instruction following / agentic: 94 / 63 / 152 / 158 millinats per character; Maverick's text was used for instruction following only | [3] |
| Teacher's real weights, for a hidden teacher | Beam's weights scoring the student's own samples, 10 statistics: best AUC 0.66; a student with hidden Beam reads 0.323, its twin without Beam 0.318 | [6] |
| Weight-direction test on gpt-oss | Self-derived update directions against the recovered change on 9,555,148,800 coordinates: 1 of 3 keyed cells ranks first, 0 of 3 pass the pre-declared tests, and the same teacher also ranks first for a capability with no keyed teacher | [8] |
| Signed rounding test on Gemma-12B (pre-registered) | A signed two-stage reading of the bf16 mark against each teacher's text: keyed teacher wins 0 of 8 (1 of 8 after shuffling); 0 of 4 fixed calls right; score on the three public Gemma-12B students 49.26, below the 50.00 of an empty answer | [1, 00:25] |
| Layer-profile split by capability, gpt-oss | Held-out error 6.5% and 6.9% worse than a fit on outside models only | [8] |
| Tokens from self-training energy, gpt-oss | 0.00246 and 0.00236 million tokens read; 296.227 million true | [8] |
| Task-vector peeling | Subtracting an adapter trained on the visible teacher lowers its style reading from .54/.89 to .08/.12, but the hidden teachers stay at rank 4 to 7 of 7; at eight times the adapter the untouched control also shows a teacher at rank 1 | [15] |
| Spill table | 45 adapters on an unrelated model (Qwen2.5-7B) explain 0.00 to 0.02 of the variance of the students' panel residuals (8 of 8 public students) | [16] |
| Identity questions, sampled answers | 127 and 120 of 128 gpt-oss answers name OpenAI (the name probability of section 3 does work, for three teachers). Having the student first say "I am Inkling" leaves a hidden teacher at rank 6, 8, 8 of 8 | [3][10] |
| Forced openers and forced reasoning channel | Forced reasoning text reads "other" 0.38 to 0.65 and the hidden teacher at most 0.16; adding forced-opener continuations to a fitted model lowered its one-student-out public score from 70.71 to 68.20 | [3][12] |
| Sampling cut-off of the teacher as a fingerprint | 24 of 51 jumps positive against 25 of 48 at a sham cut-off; 0 of 4 capabilities | [3] |
| Relearning speed | Fine-tune gain corrected for the starting level: AUC for hidden teachers 0.50, 0.50, 0.21 (0 of 3 students) | [1, 22:43][17] |
| Top hidden cell added to every student | Public family out 86.75, private 70.62 (first failure mode of section 7) | [4] |
| Reading the weight marks as a count of hidden cells | Public family out 89.9; 92.19 without it | [4] |
| Stage-by-stage replay script of the gpt-oss analyst, run unchanged on the other gpt-oss checkpoints under a rule written down beforehand | 4 of 4 named stages right and 0 false on the two public students (one stage apart, not independent), and the single stage of one private student right; on the two-stage private student the top row led by 0.002 nats against a standard error of 0.013 and would have added a teacher that is not there. Not adopted; the decision was made with the key in view | [1, 00:50] |

## 7. What transfers to a real case

The real case: a newly released open-weight model is suspected of distillation from one of several models
whose weights or text we hold.

**Usable on any model.** Style, the panel, fine-tune-and-compare and self-naming need the checkpoint, text
sampled from each suspected teacher, and a few unrelated public models. The universal variant, which has
the first three and the bf16 gate but not self-naming, scores 85.95 public with a family held out and 77.05
private [4]. Holding a teacher's weights added little: a teacher's own weights did not detect it when
hidden (AUC 0.66) [6].

**Dependent on the release format.** The power-of-two mark needs a model trained in 32-bit and stored in
bf16, starting from a release that was cast once; then "trained since release" is decided against a null of
zero with no constant [7]. It fails when the vendor's own release was re-stored (Apertus), needs another
reading and one labelled file when the release was averaged (Llama-70B, gpt-oss attention), and does not
apply to 32-bit checkpoints or merges [7]. The restored copy exists only where the release sits on a coarse
storage grid [8]. The embedding-row step needs untied input embeddings that carry the even/odd pattern,
here only Llama-70B [11][19]. None of these names a teacher; they count stages, gate the other steps and,
on Llama-70B, point at capabilities.

**Specific to this challenge** (inferred, not measured): the constants fitted on nine students, the dropped
nemotron column and any prior from the keys.

**Measured failure modes.**

- *Spill in single-teacher students.* A student trained on one teacher shows a second, stylistically close
  teacher in the panel step as strongly as a truly hidden one: z 4.0 (before a correction for stylistic
  neighbours) in a public student whose key has one teacher; true hidden cells read 1.4 to 4.2 [6]. A rule
  that adds the top non-visible teacher to every student scored 86.75 on public and 70.62 on private. Every
  trained public student has a teacher that style does not show, while the private split contains students
  whose only teacher is the visible one [4][5]. In a real case with one likely teacher this is the main
  risk; the stage count from the weights is the check we used for it.
- *Subject blurring.* Training on a teacher for one capability changes the student on all four. A teacher
  used for instruction following reads 0.52 to 0.91 in style on reasoning and math and 0.22 on instruction
  following; the style maximum names the keyed capability for 2 of 5 visible teachers [5]. Inside a present
  teacher's panel column the best capability reading is right in 11 of 15 public cases [6]. On the holdout a
  visible teacher used for reasoning was put on another capability in 4 of 4 cases [1, 00:35]. "Which
  teacher" is more reliable than "for what".
- *Depth.* A teacher under two later stages is the weakest call: 0.39 and 0.44 in the panel step on the two
  public gpt-oss students [6]. On the holdout the three missed teachers are all the first-round teacher
  beam [1, 00:35].
- *A candidate that resembles the base.* Both untouched public students read one candidate (nemotron)
  higher than any trained student does [5].

## Sources

Paths are relative to the project root. Every number above was copied from one of these files.

1. `notes/ISOLATION_LOG.md` (dated one-line results; cited with the line's UTC time where one line is meant)
2. `notes/ISOLATION_BRIEF.md` (task, scoring, organiser's rules and addendum)
3. `agents/GLMPOC/FINDINGS.md` (first isolation results, rules in order received, scorer check)
4. `results/FableCap/candidates.md` (decision-rule table: all versions, provenance of each ingredient, what
   each reads, family-specific ablations, per-student public scores). Numbers are from the 23:52 UTC state,
   kept as `results/Cap2/before_rerun/candidates.md`; the live file was regenerated at 00:09 UTC
5. `agents/FableCap/FINDINGS.md` (the decision rule, capability statistic, freeze)
6. `agents/FableUnmask/FINDINGS.md`, `agents/FableUnmask/README.md` (panel of unrelated public models)
7. `agents/WeightFable/FINDINGS.md` (bf16 power-of-two mark, even/odd reading, held-out files)
8. `agents/ThinkWeight/FINDINGS.md` (gpt-oss storage grid, restored copy, energy, negative tests)
9. `agents/LoraSelf/FINDINGS.md` (fine-tune-and-compare runs and settings)
10. `agents/IdentLeak/FINDINGS.md` (self-naming, identity priming)
11. `agents/RowKick/FINDINGS.md`, `results/RowKick/summary_fe289b.md` (embedding rows)
12. `agents/IsoPipe/FINDINGS.md`, `results/IsoPipe/LOG.md` (earlier pipeline; forced-opener feature)
13. `results/FableCap/HOLDOUT_README.txt` (holdout command and state)
14. `agents/Box/BRIEF.md` (brief given to the sandboxed analysts)
15. `agents/Peel/FINDINGS.md` (task-vector peeling)
16. `agents/LoraSpill/FINDINGS.md` (spill table)
17. `agents/FableLit/IDEAS.md` (literature and CPU checks)
18. `results/WeightFable/dose_9a2b75.json` (field `p_more_than_one_kick`)
19. `agents/NameRow/FINDINGS.md` (teacher name read from Llama-70B embedding rows; not in the rule)
20. `results/Box/378bfb/report.md`, `results/Box/fe289b/report.md`, `results/Box/9a2b75/report.md`
    (sandboxed analysts' own reports)
21. `results/Box/grades.json` (orchestrator's grades of the sandboxed analysts)
