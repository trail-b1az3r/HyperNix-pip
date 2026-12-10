# Simmer — train on less GPU, without running out of memory

New in 0.73.1. Module: `hypernix.training.simmer`; flags on `hnx train run`
and `hnx flash train`.

```bash
hnx train run --model-dir m --dataset d.txt --out-dir o --gpu-use 50%
hnx train run ... --vram-limit 6GiB          # or 60%
hnx flash train --data corpus.jsonl --vram-limit 5GiB --gpu-use 70%
HNX_GPU_USE=50% HNX_VRAM_LIMIT=6GiB hnx train run ...   # the same, from the environment
```

Turn the heat down: leave most of the card to something else, or fit in less
memory than the run would take, and pay in **time** rather than with an
out-of-memory error. It never makes anything faster, and the summary at the
end says what it cost.

## GPU use

`--gpu-use 50%` times each step to the moment the GPU finishes it, then
waits as long again, so the GPU is busy about half the time: what
`nvidia-smi` shows as utilisation, and with it power and heat, comes down.
The run takes `1 / gpu-use` times as long. Below 5% is refused.

## VRAM

`--vram-limit 6GiB` (or a share, `60%`) does two things:

1. **A hard cap** on PyTorch's allocator for this process
   (`torch.cuda.set_per_process_memory_fraction`): the run cannot take more,
   whatever it does.
2. **Splitting instead of failing.** A step that runs out of memory is
   caught, everything it allocated is released, and the *same* step runs
   again with the batch split into twice as many pieces, each piece's
   gradient added up before the optimizer steps. Each piece's loss is
   weighted by its share of the batch, so the gradient is the whole batch's
   (exactly, for a mean loss over rows of equal length; dropout draws
   differ). The split that worked is kept, so finding it costs once.

It splits down to one row at a time. If one row does not fit, splitting
cannot help, and it says what can: `--gradient-checkpointing`, a shorter
context, or a higher limit. With `hnx flash train --micro-batch auto` the
micro-batch is measured inside the limit.

`--vram-limit` and `--fuse-optimizer` do not go together: one adds up a
step's gradients before stepping, the other steps on each as it arrives.

## What it does not do

Change the card's clocks or power limit: that is [FuseBox](FuseBox.md),
which needs privileges this does not and holds a temperature instead.
Lowering the power limit is the cheaper way to make a card cooler;
`--gpu-use` is the one that leaves it free for something else.
