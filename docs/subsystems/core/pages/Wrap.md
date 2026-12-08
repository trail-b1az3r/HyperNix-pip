# Wrap

`hypernix.wrap` puts HyperNix0xV3, V3-2 and V3-3 (`hnx brew new -E`) behind
the interfaces other libraries take, so their tools work on these models
without a conversion step or a patched library:

| Library | What you get |
|---|---|
| Transformers | `HyperNixForCausalLM`, a `PreTrainedModel`: `generate()`, `pipeline("text-generation")`, `Trainer`, PEFT, `save_pretrained` / `push_to_hub`, `AutoModelForCausalLM` (model type `hypernix_native`) |
| lm-evaluation-harness | lm-eval's own `hf` model (`HFLM`) on the wrapper, registered as `hypernix-hf`; `benchie lm-eval --engine hf` |

The forward pass is the native model's, so the logits are HyperNix's own.
On `ray0rf1re/hyperNix.4-nano` the wrapper's logits equal the native model's
exactly, and an exported copy reloads with a difference of 0.0.

Install: `pip install "hypernix[wrap]"` (Transformers 5.10 or later), plus
`hypernix[lmeval]` for lm-eval.

## Python

```python
from hypernix.wrap import from_pretrained

model, tokenizer = from_pretrained("ray0rf1re/hyperNix.4-nano")   # folder, brewed name or Hub repo
enc = tokenizer("The tide pool is full of small creatures that", return_tensors="pt")
out = model.generate(**enc, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

* **`loops=`** reaches V3-2 and V3-3's looped core, in `model(...)` and in
  `model.generate(...)`.
* **`labels=`** gives the shifted cross-entropy, so `Trainer` and PEFT train
  through the wrapper (V3's mixture-of-experts auxiliary loss is added while
  training).
* **Padded batches** work on either side. A row with masked tokens is run on
  its real tokens alone, because Tidepool pools whole chunks into summaries
  and a pad token would leak into them. Padded positions get zero logits.
* **The tokenizer** is the model's `tokenizer.json`. With no
  `tokenizer_config.json`, `<|endoftext|>` (or `</s>`, `<eos>`) from the
  vocabulary is the end-of-text and pad token.

## Command line

```bash
hnx-wrap generate ray0rf1re/hyperNix.4-nano "The tide pool" --max-new-tokens 40 [--loops 3]
hnx-wrap export   ray0rf1re/hyperNix.4-nano ./nano-hf [--push owner/nano-hf] [--private]
hnx-wrap lm-eval  ray0rf1re/hyperNix.4-nano --tasks arc_easy,hellaswag --limit 200 --batch-size 8
```

`export` writes `config.json` (model type `hypernix_native` with an
`auto_map`), the weights, the tokenizer and a one-line `modeling_hypernix.py`.
On any machine with HyperNix installed, it loads with:

```python
AutoModelForCausalLM.from_pretrained("./nano-hf", trust_remote_code=True)
```

Once `hypernix.wrap.hf` is imported (`from hypernix.wrap import from_pretrained`
does this), `trust_remote_code` is not needed. Importing `hypernix.wrap` alone does not
register the model type, and `AutoTokenizer.from_pretrained` on the folder asks whether to
run its custom code, so pass `trust_remote_code=True` there too.
`--push` uploads the folder with your `HF_TOKEN`.

## lm-eval

```python
import lm_eval, hypernix.wrap.lmeval
lm_eval.simple_evaluate(model="hypernix-hf", model_args="pretrained=ray0rf1re/hyperNix.4-nano,batch_size=8",
                        tasks=["arc_easy"])
```

`benchie lm-eval MODEL --engine hf` and `hnx-wrap lm-eval` run the same thing,
and save each task as a Benchie run. Benchie has two engines:

* **`native` (the default)** scores one request at a time with HyperNix's
  own runner.
* **`hf`** uses lm-eval's batching, truncation and `generate()`: the number
  to compare with other models' lm-eval `hf` results.

The two engines agree. On `hyperNix.4-nano` (arc_easy and lambada_openai, 24
items each):

* the accuracies were identical;
* perplexity agreed to six significant figures;
* every request's log-likelihood agreed to within 1e-5.

## What is different from a stock Transformers model

* **No KV cache in `generate()`.** Each step reruns the sequence, as the
  native `generate` does. Tidepool's summaries and Keel's slots are not a
  per-token cache that Transformers' `Cache` classes can hold. V3-3's
  compact cache is reached through the native model: `model.model.new_cache()`
  and `model.model.generate()`.
* **The model type is `hypernix_native`, not `hypernix0x_v3`.** It stays
  usable alongside a Transformers release that adds the upstream port; a
  `hypernix0x_v3` checkpoint (for example `ray0rf1re/hyperNix.4-nano-hf`)
  needs that port.
* **HyperNix0xV2 and Brewer models are refused.** They have Ministral's
  layout: convert them to `MinistralForCausalLM` and use Transformers
  directly.
