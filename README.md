# J-Scope

An instrument for looking at a language model's workspace directly: type a prompt,
watch which concepts light up *inside* the model — including concepts the prompt
never names — then push a concept in yourself and watch the output probabilities
move.

It is a small FastAPI server around two operations on Qwen3.5-4B and a pre-fitted
**Jacobian lens**: a *readout* (`lens.apply()` at every layer and token) and an
*injection* (turn a word into a direction and add it to the residual stream). The
front end is one self-contained `static/index.html` — React over the two endpoints.

A 72-second narrated tour of the tool is in [`video/`](video/) (rendered file:
`video/renders/`).

> **What the numbers mean.** Every value the UI shows is a live measurement from
> the model — a next-token probability, a KL divergence, a concept's projection.
> Nothing is illustrative. Where a reading is partly an artifact of how the lens
> works (see *erasure* below), the tool says so on the page rather than letting the
> number stand unqualified.

## Run it

Needs Python 3.12 and, for the real engine, a GPU (CUDA), Apple Silicon (MPS), or
patience (CPU). The model (~8 GB) and lens download from Hugging Face on first run.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install git+https://github.com/anthropics/jacobian-lens

# device is auto-picked: cuda, else mps, else cpu
HF_HUB_DISABLE_XET=1 .venv/bin/python server.py
```

Then open <http://127.0.0.1:7801>.

`HF_HUB_DISABLE_XET=1` matters on a machine with no Hugging Face token: the Xet
transfer backend returns 401 for anonymous downloads while the classic CDN path
does not.

**No GPU, or just want the UI?** `--mock` serves synthetic data with the same
shape, so the front end runs anywhere. Mock numbers are fiction and the badge in
the top-right says so.

```bash
.venv/bin/python server.py --mock
```

Sanity-check the real engine before trusting it:

```bash
HF_HUB_DISABLE_XET=1 .venv/bin/python smoke.py
```

That runs the silent-`Italy` readout and a `France` injection sweep and prints
both. If `Italy` does not ignite, the lens and the model are mismatched and
nothing downstream means anything.

## The two halves

**The ignition grid** is the workspace at every layer and every token. Each cell is
coloured by the probability the lens assigns to a concept you are tracking — and
the concept need not appear in the prompt. That is the point: ask for the currency
of "the country shaped like a boot" and `Italy` lights up mid-stack without ever
being written down. Toggle to the plain logit lens to see how much of that is
invisible without the Jacobian.

**The injection bench** goes the other way. A concept word becomes a direction:

```python
v = lens.jacobians[layer].T @ W_U[token_id(word)]   # then normalised
hidden[:, positions] += alpha * mean_residual_norm[layer] * v
```

α is expressed in multiples of the mean residual norm at that layer, so it means
the same thing at every depth. The bench shows the next-token distribution before
and after, as paired bars.

### Editing cells, and why the grid lies about erasure

Cells are editable — `cells=[[layer, position], ...]`, an arbitrary set rather than
a rectangle. Three rank-1 operations, nothing zeroed or flattened:

```python
add:     h += alpha * v          # v is a unit vector
erase:   h -= (h @ v) * v        # project the concept out
replace: erase, then add
```

At (L11, `' boot'`) the Italy direction accounts for **16% of the residual's norm**
and erasing it rotates the vector by ~9° (cosine 0.987, the other 2559 dimensions
untouched). Project Italy out of the `' boot'` column and next-token goes from
`' euro'` (0.143) to `'\n'`.

**But do not read the grid as proof the concept is gone.** The lens reads a concept
by projecting onto `v`; erase removes exactly that projection, so P(concept)
collapsing to 0 after an erase is *partly tautological*. The model disagrees with
the grid:

| cut at `' boot'` | P(euro) | KL |
|---|---|---|
| nothing (baseline) | 0.143 | — |
| L0–L7, below where Italy forms | 0.131 | 0.00 |
| L8–L11, where it forms | 0.091 | 0.08 |
| L12–L21, after it has formed | 0.035 | 0.36 |
| L8–L21, the whole column | 0.023 | 0.46 |

After cutting L8–L11 the grid claims Italy is gone above — yet the model still
answers `euro` at 0.091. `v` is a 1-D projection of the concept, not the concept.
Trust the next-token distribution for whether a concept is really gone; treat the
grid as a view, not ground truth.

### The vector mixer

Pick some cells and get one slider per tracked concept — each concept's *shadow* on
that vector, in multiples of its natural amplitude (`0` = gone, `1` = as loud as the
real word). Every slider opens where the vector already sits, so dragging one is
literally moving the vector along that axis, with the next token updating live:
`h += (s·natural − h·v)·v`, all concepts at once.

On the boot riddle with the `' boot'` column picked:

| Italy | Japan | answer | P(euro) | P(yen) |
|---|---|---|---|---|
| 0.65 (rest) | 0.18 (rest) | `euro` | 0.136 | 0.000 |
| **0** | 0.18 | `\n` | 0.021 | 0.003 |
| 0 | **1** | `yen` | 0.000 | 0.276 |

Dial Italy out and Japan in and the model comes to believe the boot-shaped country
uses the yen — nothing in the prompt changed, only the vector at those cells.

## Read the damage, not just the win

The bench reports KL divergence from the baseline and lists the tokens that moved
most that you never asked for. This is deliberate: pushing hard enough at every
position does not steer the model, it breaks it — the output "parrots" the injected
word instead of using it. Turn α up and watch the distribution come apart. The α
sweep plots P(concept) and KL together; the useful amplitude is the window where
the concept has risen and KL has not yet exploded. The slider is annotated with the
**natural amplitude** — how loud the concept is when the fact is simply written into
the text — as an honest reference point.

## Embed it in a blog, with no model behind it

The tool answers a live model, but you can hand someone a frozen slice of it that
runs anywhere — a static page, no GPU, no server, droppable into a blog `<iframe>`.

The mechanism is built in. **Freeze session** (button, top-right) bakes every
response you have looked at into `window.__JSCOPE_FROZEN__` inside a standalone copy
of the same `index.html`; the frozen page looks answers up by the exact key the live
page used and never touches the network.

A frozen page can only replay what was baked, and it is honest about that. The
presets, the ignition grid, the concept trajectory, and the vector mixer stay fully
interactive — the mixer snaps each slider to the nearest baked point, so its euro→yen
walk feels live. Every other control (editing the prompt, the logit-lens toggle,
picking cells, the injection bench, the α sweep) would feed the model a *new* input,
so the frozen UI disables it and marks it **needs model** rather than dead-ending or
inventing a number.

A pre-baked tour of the six presets ships at **[`embed/index.html`](embed/)** — open
it directly, or iframe it. To regenerate it (after changing presets, or to bake your
own interactions), run the tool live and drive it through the presets:

```bash
# 1) start the real engine
HF_HUB_DISABLE_XET=1 .venv/bin/python server.py
# 2) in another shell: drive the presets and write embed/index.html
.venv/bin/pip install playwright && .venv/bin/playwright install chromium
.venv/bin/python scripts/make_embed.py --out embed/index.html
```

`make_embed.py` opens the real UI, clicks through each preset (and sweeps the mixer
so its frozen slider snaps smoothly), then writes the frozen page — so every baked
number is one the live model actually produced. Running the full 4B model *in the browser* (via
WebGPU) is possible in principle but means multiple GB of download, which is why the
frozen-slice approach is the practical one for the web.

## Limits

- Concepts must be **single tokens** under the leading-space convention
  (`" France"`), and are rejected out loud otherwise — the injection direction is
  built from exactly one token id. `" 1"` tokenizes to `[' ', '1']`, whose first
  piece is the bare space token (enormous probability); taking it would read a
  triumphant 0.98 that means nothing.
- That convention is prose-shaped. Code tokens have no leading space — the lens
  reads `.println` fine, but you cannot name it as a "concept" here, so it scores
  ~0. A low peak means your probe missed, not that the model lacks the concept.
- The lens is **not limited to the corpus it was fitted on.** Its vocabulary is the
  model's own unembedding (248,320 tokens); the 1000 wikitext samples only estimate
  the linear map. It reads `意大利` on an English prompt. What the fitting
  distribution limits is the *fidelity of the linear approximation*, not the range
  of concepts.
- Prompts are capped at 64 tokens. One forward pass at a time, under a lock — an
  instrument, not a serving stack.
- Qwen3.5 is a hybrid: the lens has entries for a subset of layers, and only those
  can be read or written.

## What this is built on

- **The Jacobian lens** — a per-layer linear change of basis fit to make the
  residual stream readable through the model's own unembedding. Reference
  implementation: [`anthropics/jacobian-lens`](https://github.com/anthropics/jacobian-lens).
- **The pre-fitted lens weights** for Qwen3.5-4B come from the public
  `neuronpedia/jacobian-lens` repository (revision `qwen-n1000`, fit on 1000
  wikitext samples).
- **The model** is [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B).

J-Scope is a viewer over these — a change-of-basis observer, not a new model. It
makes no claim beyond what a forward pass through Qwen3.5-4B and this lens shows.

## License

MIT — see [LICENSE](LICENSE).
