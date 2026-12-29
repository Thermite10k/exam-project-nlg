# Exam Answer Guide: Comparing Text Generation

Use this guide to prepare the report and oral discussion. Replace every reference
value below with your own completed run's results when reporting your experiment.
The numerical example table is copied from the supplied exam material; it is not
evidence that your run produced those results.

## 1. Short project summary

> I compare language-model prediction and story-generation behavior using the
> provided evaluation data. For language modeling, I score the same original
> OpenWebText tokens with DistilGPT-2 and GPT-2 Small and report pooled
> cross-entropy and perplexity. For generation, I use the same 40 Quest
> creative-writing prompts with SmolLM2-360M-Instruct and compare greedy,
> beam search, and nucleus sampling. I report speed, output length, repetition,
> diversity where seeds permit it, and blinded human ratings for relevance and
> coherence. The goal is to explain the quality-diversity-speed trade-off, not
> to claim that one metric alone identifies the best method.

## 2. What is being compared?

| Evaluation | Data | Model(s) | Main question |
|---|---|---|---|
| Language modeling | 200 original OpenWebText documents | DistilGPT-2 and GPT-2 Small | Which model assigns higher probability to the same original text? |
| Story generation | 40 fixed Quest creative-writing prompts | SmolLM2-360M-Instruct | How do decoding choices trade off quality, diversity, repetition, and speed? |

The project also provides 200 OpenWebText development documents and 10 separate
story prompts. They are for tuning, not for replacing the evaluation data.
The Quest prompts are a documented course adaptation: the source instructions
are shortened, so this is not an exact reproduction of an external benchmark.

## 3. Shared generation protocol

The supplied baseline compares these methods on the same prompts:

| Method | How it chooses the next token | Seeds |
|---|---|---|
| Greedy | At each step, choose the single token with the highest probability. This is deterministic, but a locally best choice need not produce the best complete story. | One deterministic run |
| Beam search | Keep the three best partial sequences (beam width 3); expand each with likely next tokens, then continue with the best-scoring sequences. The final sequence is selected using its accumulated score and the configured length penalty, not by making one independent greedy choice at each step. | One deterministic run |
| Nucleus sampling | Form a smallest high-probability set of candidate tokens whose cumulative probability reaches `top_p=0.9`, then randomly sample the next token from that set. Temperature is `1.0`; `top_k=0` adds no top-k cap. The random choices can differ by seed. | Three seeds: 42, 43, 44 |

The shared setup uses batch size 1, KV caching, up to 256 new tokens, EOS
stopping, and 10 warmups. Timing includes tokenization, generation, and decoding;
it excludes model loading and evaluation. A method that reaches the token limit
may have produced an unfinished story.

For a fair comparison, keep the prompt set, model revision, token budget,
generation settings, hardware, and measurement procedure fixed across methods.
If you change a setting, record it and do not silently compare it with results
from the original protocol.

## 4. Metrics: what they mean and what they do not mean

### Language-model loss and perplexity

- The models score the original document text using gold preceding tokens.
- A **gold token** is the actual next token in the reference document. It is the
  target whose probability is scored; it is not necessarily the token with the
  highest probability under the model. The model's most probable token may be a
  different token. The scoring procedure then advances through the reference
  text, using its preceding tokens as context.
- The protocol uses a context of 1024 tokens and stride 512; each target token
  after the first is scored once.
- Cross-entropy is average negative log probability per token. Perplexity is
  `exp(cross-entropy)`. Lower values mean better prediction of this text under
  this scoring protocol.
- There is one perplexity result per language model. Changing greedy, beam, or
  nucleus decoding cannot change this score because decoding is not used to
  compute it.
- The models must be scored on the same tokens with compatible tokenization and
  protocol. OpenWebText may overlap with model pretraining, so the scores are
  not a clean measure of generalization to unseen data.

### Generation metrics

- **Seconds:** Mean measured generation time. Lower is faster under the reported
  hardware and timing procedure; it is not a hardware-independent property.
- **Words:** Mean number of generated words. Shorter output can partly explain
  lower latency, so speed should be interpreted alongside length.
- **Repetition:** Fraction of generated word trigrams that are repeats:
  `1 - (number of unique word trigrams / number of word trigrams)`.
  Lower means fewer repeated trigrams, not necessarily better writing.
- **Diversity:** Mean pairwise trigram-set Jaccard distance between seed runs,
  comparing outputs for the same prompt. Higher means more lexical variation.
  It is unavailable for methods with only one deterministic run and does not
  establish semantic or literary quality.
- **Token-limit fraction:** Fraction of outputs that use the full token budget
  without ending at EOS. Inspect these outputs for incomplete stories.
- **Human ratings:** Blind ratings of relevance and coherence from 1 (very poor)
  to 5 (excellent), using the same 30 prompts per method. Human judgment is
  needed because automatic diversity and repetition metrics do not measure
  whether a story is useful or coherent.

### Formula reference

Let \(x_{d,i}\) be token \(i\) in document \(d\), \(P\) the number of prompts,
and \(R\) the number of runs/seeds for a method.

**Pooled cross-entropy and perplexity.** The score pools target-token losses
across documents; it does not average document-level perplexities. The first
token of each document is not a target. The context \(c_{d,i}\) is the
preceding gold text available within the model's context window.

$$
\mathrm{CE}
= -\frac{1}{N}\sum_d\sum_{i=2}^{T_d}
\log p_\theta(x_{d,i}\mid c_{d,i}),
\qquad
\mathrm{PPL} = \exp(\mathrm{CE})
$$

Here \(N=\sum_d(T_d-1)\) is the number of scored target tokens, and the log is
the natural logarithm, so cross-entropy is in nats per token.

**Repetition.** If an output has \(n\) word trigrams in total and \(u\) unique
word trigrams:

$$
\mathrm{repetition}=1-\frac{u}{n}
$$

The score is 0 when there are no repeated trigrams. Outputs shorter than three
words have no trigrams and receive 0.

**Jaccard distance and diversity.** For two outputs \(a\) and \(b\), let
\(A\) and \(B\) be their sets of unique word trigrams:

$$
d_J(A,B)=1-\frac{|A\cap B|}{|A\cup B|}
$$

For diversity, this distance is computed between runs for the same prompt and
then averaged over valid prompt/run pairs:

$$
\mathrm{diversity}
=\frac{1}{|K|}\sum_{(p,r,s)\in K}
d_J(G_{p,r},G_{p,s})
$$

Here \(G_{p,r}\) is the trigram set for prompt \(p\) in run \(r\), and \(K\)
contains pairs of runs for the same prompt where both sets are nonempty. If a
method has only one run, diversity is not available.

**Generation means and seed variability.** For a per-output measure \(m\)
(seconds, words, or repetition), the evaluator first averages over prompts in
each run, then averages those run means:

$$
\bar m_r=\frac{1}{P}\sum_{p=1}^{P}m_{p,r},
\qquad
\bar m=\frac{1}{R}\sum_{r=1}^{R}\bar m_r
$$

For multiple seeds, the reported seed standard deviation is the sample standard
deviation of the run means:

$$
s_m=\sqrt{\frac{1}{R-1}
\sum_{r=1}^{R}(\bar m_r-\bar m)^2}
$$

It is unavailable for a single run. This captures variation across seeds, not
variation across every individual output as if outputs were independent.

**Token-limit fraction and rating means.** If \(I_{p,r}=1\) when an output hits
the token limit and 0 otherwise, then:

$$
f_{\mathrm{limit}}=
\frac{\sum_{r=1}^{R}\sum_{p=1}^{P}I_{p,r}}{PR},
\qquad
\bar q=\frac{1}{M}\sum_{j=1}^{M}q_j
$$

Here \(M\) is the number of nonblank human ratings (or judge scores, if reported
separately), and \(q_j\) is one relevance or coherence score. Keep human and
LLM-judge averages distinct.

### Optional LLM-as-judge evaluation

An LLM judge can rate many stories without requiring you to read every output.
The exam material presents this as an **additional** metric, so do not describe
judge scores as human ratings or silently substitute them if the course expects
the blind human-rating sheet.

For a reproducible, less biased comparison:

1. Choose one judge model and exact version before scoring; use the same one
   for every method. Record its name, version, date, and decoding settings.
2. Score each response independently using the same prompt and rubric. Give the
   judge only the story prompt and response—not the generation method, model,
   seed, or private key. Use randomized anonymous item IDs.
3. Use a fixed 1–5 rubric. For example, relevance 1 = unrelated to the prompt,
   3 = partly addresses it, 5 = directly fulfills it; coherence 1 = difficult
   to follow or contradictory, 3 = understandable with notable gaps, 5 =
   logically consistent and easy to follow. Scores 2 and 4 are intermediate.
4. Score the same prompt subset for each method. To align with the existing
   rating workflow, use its same 30 prompts per method and the primary output
   for each method. If you instead judge every output or every sampling seed,
   state that explicitly and aggregate by prompt/method; do not treat multiple
   seeds for one prompt as independent prompts.
5. After scoring, restore the method labels locally and report mean scores and
   the number of judged responses per method. Keep the mapping private. If
   possible, compare the judge with human scores on the same subset and report
   their agreement; otherwise state that agreement was not checked.

Example scoring prompt:

```text
You are evaluating one generated story. Do not guess which model or method
produced it. Judge only how well the response addresses the supplied prompt.
Do not reward length or ornate wording by itself.

Relevance: 1 = unrelated; 3 = partly addresses the prompt; 5 = directly
fulfills it. Coherence: 1 = difficult to follow or contradictory;
3 = understandable but with notable gaps; 5 = logically consistent and easy
to follow. Use 2 and 4 for intermediate cases.

Prompt: {prompt}
Response: {response}

Return only valid JSON with integer scores and a brief evidence note:
{"relevance": 1, "coherence": 1, "evidence": "short phrase"}
```

Keep the prompt text and rubric fixed. If the judge supports sampling controls,
use a deterministic setting such as temperature 0 and record it. Treat judge
scores as model-based estimates, not ground truth: judges can favor verbosity,
style, or position, and may miss subtle errors. The supplied `evaluate.py`
computes the project's automatic metrics and rating sheet; it does not run an
LLM judge, so judge scoring and aggregation must be done separately unless you
add and validate code for it.

## 5. Results to report

Use your own `lm_results.csv` and `generation_results.csv`. State the model,
dataset, protocol, hardware, and backend. For stochastic sampling, report
variation across seed means as well as the mean; do not imply that one seed is
the whole result. Report human-rating counts so it is clear how many ratings
were available.

The following values appear in the supplied exam presentation as an example.
Use them only as a reference for interpreting results; do not label them as
your measurements unless your completed output files match:

### Presentation reference: language modeling

| Model | Cross-entropy | Perplexity |
|---|---:|---:|
| DistilGPT-2 | 3.428 | 30.81 |
| GPT-2 Small | 3.168 | 23.75 |

The presentation reports 200 documents and 264,756 tokens. Its interpretation
is that GPT-2 Small predicts this evaluation text better, not that it must
generate better stories.

### Presentation reference: generation

| Method | Seconds | Words | Repetition | Token-limit fraction |
|---|---:|---:|---:|---:|
| Greedy | 3.77 | 204.6 | 10.46% | 97.5% |
| Beam (width 3) | 5.04 | 197.1 | 8.65% | 95.0% |
| Nucleus (`p=0.9`) | 3.55 | 186.2 | 0.62% | 74.2% |

The presentation reports nucleus cross-seed trigram diversity of 0.9957. This
indicates high lexical variation under that metric, not automatically better
stories. It also notes that quality scores are missing from the automatic
summary; human ratings are needed for a quality comparison.

## 6. How to discuss the trade-offs

Use this structure, filling in your measured values:

1. **Quality:** Compare relevance and coherence ratings, then inspect examples.
   Say which method appears stronger and whether the ratings or examples are
   mixed. Do not infer quality from perplexity or diversity alone.
2. **Diversity and repetition:** Explain whether sampling changes trigram
   diversity or repetition compared with deterministic decoding. Note that
   varied wording can still be irrelevant or incoherent.
3. **Speed and length:** Compare time and words together. A faster method may
   simply have generated fewer words; do not attribute the entire speed
   difference to the decoding algorithm without qualification.
4. **Completion:** Report the fraction reaching the token limit and inspect
   representative long outputs. A high limit fraction can mean the 256-token
   budget cuts off stories before they finish.
5. **Overall choice:** State which method you would choose for the intended use
   and what trade-off supports that choice. Make clear if no method dominates
   on all measures.

Choose three illustrative examples from the actual outputs. Prefer comparing
the methods on the same prompt, and include enough text to show a meaningful
difference. Briefly identify strengths and weaknesses; avoid cherry-picking
only unusually good outputs.

## 7. Likely oral questions and concise answers

### Why evaluate language modeling and generation separately?

Perplexity measures how well a model predicts reference text with gold context.
Generation also depends on the decoding strategy and must be judged for
relevance, coherence, repetition, diversity, and speed. Better perplexity does
not guarantee better generated stories.

### Why is perplexity unaffected by the decoder?

The scoring pass evaluates the reference tokens directly. Greedy, beam, and
nucleus decoding are used only when generating new continuations.

### Why use the same prompts and generation settings?

They control the inputs and compute conditions, making differences between
decoding methods easier to attribute to the method rather than to different
prompts or budgets.

### What is the difference between greedy, beam, and nucleus decoding?

Greedy picks the most probable next token at each step. Beam search keeps
several candidate continuations and selects among them using sequence scores.
Nucleus sampling randomly samples from a probability-ranked set whose
cumulative probability reaches `top_p`; it can produce different outputs across
seeds.

### Does high diversity mean a method is better?

No. The metric measures lexical variation between sampled outputs for the same
prompt. It does not measure relevance, coherence, factuality, or usefulness.
Use it alongside human ratings and example inspection.

### Why report multiple seeds for nucleus sampling?

Sampling is stochastic. Multiple seeds show how much results vary and reduce
the risk of drawing a conclusion from a lucky or unlucky run. Greedy and beam
are deterministic under this setup, so the baseline uses one run for each.

### What are the main limitations?

The evaluation uses a limited set of 40 creative prompts and small baseline
models. OpenWebText may overlap model pretraining. The Quest prompts are a
course adaptation. Automatic metrics are incomplete measures of writing
quality, human ratings can be subjective, and timing depends on hardware and
software. Token-limit truncation can also affect apparent quality and length.

### What did the hardware/backend affect?

Report the actual device, backend, model and driver versions, and any relevant
stability issue. DirectML is an optional preview backend; a completed DirectML
run is valid to report with its hardware and settings, but timing should not be
compared to runs on different hardware as if the conditions were identical.
Do not treat an incomplete run as a result.

## 8. Running and validating the project

From the project directory, optional code checks run without downloading models:

```powershell
.\.venv\Scripts\python.exe -m unittest test_project -v
```

For a final DirectML experiment, use the shared full protocol (no `--quick`) and
a fresh output folder:

```powershell
.\.venv\Scripts\python.exe run.py --device directml --output results\exam-directml
.\.venv\Scripts\python.exe evaluate.py --results results\exam-directml
```

If that folder already exists, choose another; `run.py` refuses to overwrite an
existing results directory. `--quick` is for checking execution only: it uses
two examples and a short token budget and must not be presented as final
evaluation results.

After the run, confirm that `settings.json` has `"status": "complete"`. The
evaluation writes `lm_results.csv`, `generation_results.csv`, and a
`human_ratings.csv` sheet. Fill relevance and coherence ratings, then rerun
`evaluate.py`. Keep `private_key.json` away from raters because it maps blinded
items back to methods and prompts.

## 9. Final report checklist

- [ ] Report is individual and no more than three pages.
- [ ] Setup, model revisions, datasets, protocol, hardware, and backend are stated.
- [ ] Perplexity results and generation results come from completed output files.
- [ ] Means and seed variability are reported where applicable.
- [ ] Relevance/coherence ratings are included, or their absence is explicitly stated.
- [ ] Three examples illustrate actual generated outputs.
- [ ] Token-limit outputs, limitations, and the difference between diversity and
      quality are discussed.
- [ ] The report does not present the supplied presentation's example values as
      measurements from your own run.
- [ ] Bring the PDF report and runnable code to the exam; do not submit the
      project before the exam.
