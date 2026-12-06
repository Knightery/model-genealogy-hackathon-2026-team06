#!/usr/bin/env python3
"""Score one HF LlamaForCausalLM (including SmolLM2) on held-out teacher text.

Let L be total natural-log NLL / total target tokens, masking all prompts and
padding and predicting the first answer token from the last prompt position.
All scores are oriented *lower = more exhausted*, not learned from labels:

  loss       L on available examples 40..59.
  coherence  ||sum_i g_i||² / (n sum_i ||g_i||²), on the same n examples;
             g_i is the gradient of example i's *mean answer NLL*, restricted
             to the concatenated weights (not biases) of the final attention
             output and MLP down projections. No per-example normalization
             other than dividing the loss by its number of answer tokens.
  gain       L_unadapted - L_FT, both on available examples 50..59. FT tunes
             every student parameter, including embeddings and LM head, using
             AdamW (lr=2e-5, betas=.9/.999, eps=1e-8, decay=.01). Process
             examples 40..49 once, sorted, split into two near-equal batches.
             Minimize mean target-token loss per step. No dropout or clipping.
  gap        FT_gain - ICL_gain = L_ICL - L_FT. For ICL the unchanged student
             reads the first two available 40..49 prompt/answer pairs, each
             terminated by EOS, followed by the evaluation prompt and answer.
             No demonstration tokens enter the loss, and no queries see one
             another. Demonstration prefixes use the same truncation as FT.

For each requested metric m, m_z = (m - mean)/population_sd among this
student's nonexcluded candidate teachers *in the same capability*. A tied
population gives zero; an undefined statistic (insufficient data or all-zero
gradients) and its z-score are null. No keys, student metadata or reference
checkpoints are read. Teacher/cap strings group examples; they never go into
the model or configure any training rule.

For a bf16-capable GPU: full-model gain/gap keep the student resident while
fitting disposable FP32 masters. Budget ~18–20 bytes per parameter for
weights, gradients and Adam state alone (7B: 126–140 GB), plus activations,
temporary casts and logits. --batch-size 1 reduces activation memory, not
optimizer state. --metrics loss,coherence avoids full-model training/state;
--weight-dtype bfloat16 halves the frozen weights vs the FP32 study default.
"""
import argparse
import copy
import json
import math
import statistics
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from data import load_data, pack


ALL_METRICS = ('loss', 'coherence', 'gain', 'gap')
# Best pooled AUROC in this study, not a validated top-1 teacher identifier.
DEFAULT_CLI_METRICS = ('coherence',)
ADAPT_LR = 2e-5


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


@dataclass
class Targets:
    row: torch.Tensor
    pos: torch.Tensor
    ids: torch.Tensor
    counts: torch.Tensor

    @classmethod
    def from_labels(cls, labels):
        # y[:,t] is predicted by h[:,t], *not* h[:,t+1].
        y = labels[:, 1:]
        valid = y.ne(-100)
        row, pos = valid.nonzero(as_tuple=True)
        return cls(row, pos, y[row, pos], valid.sum(1))

    def nll(self, model, hidden):
        # Avoid projecting prompts/padding into a potentially huge vocabulary.
        logits = model.lm_head(hidden[self.row, self.pos])
        return F.cross_entropy(logits.float(), self.ids, reduction='none')


class ResponseNLL(torch.nn.Module):
    """Use the ordinary student backbone, then project only scored positions."""
    def __init__(self, model):
        super().__init__()
        self.student = model

    def forward(self, ids, mask, target):
        h = self.student.model(input_ids=ids, attention_mask=mask, use_cache=False,
                               return_dict=True).last_hidden_state
        return target.nll(self.student, h)


class Coherence:
    """Batched exact gradient moments without [batch, out_dim, in_dim] storage."""
    def __init__(self, block):
        self.projs = (block.self_attn.o_proj, block.mlp.down_proj)
        self.sums = [torch.zeros_like(p.weight, dtype=torch.float32) for p in self.projs]
        self.sq = self.sums[0].new_zeros(())

    def hooks(self, stack):
        io = {}

        def capture(module, args, out):
            # Starting the graph here avoids a backward through the transformer
            # trunk. Do NOT detach the down projection: it depends on o_proj.
            io[module] = (args[0].detach(), out.requires_grad_(True))

        for proj in self.projs:
            stack.enter_context(proj.register_forward_hook(capture))
        return io

    def update(self, nll, target, io):
        # Examples don't interact. The gradient of this sum w.r.t. the batched
        # output is exactly the stack of the individual examples' derivatives.
        obj = (nll / target.counts[target.row]).sum()
        delta = torch.autograd.grad(obj, [io[p][1] for p in self.projs])
        with torch.no_grad(), torch.autocast(nll.device.type, enabled=False):
            for total, proj, d in zip(self.sums, self.projs, delta):
                # The forward Linear's autocast input precision is its output
                # dtype. Accumulate outer products/moments in FP32, not bf16.
                x = io[proj][0].to(d.dtype).float()
                d = d.float()
                # g_i = D_i.T @ X_i.  ||g_i||² = <D_i D_i.T, X_i X_i.T>.
                dd = torch.bmm(d, d.transpose(1, 2))
                xx = torch.bmm(x, x.transpose(1, 2))
                self.sq.add_((dd * xx).sum())
                # Everything following these final-block projections acts
                # independently by position; D is zero off target positions.
                total.addmm_(d[target.row, target.pos].T, x[target.row, target.pos])

    def result(self, n):
        denom = float(self.sq) * n
        return float(sum(g.square().sum() for g in self.sums)) / denom if denom else None


def _vanilla(response_nll, examples, device, coherence):
    """Share one frozen forward between vanilla loss and projection gradients."""
    ids, mask, labels = pack(examples, device)
    target = Targets.from_labels(labels)
    with ExitStack() as stack, torch.set_grad_enabled(coherence is not None):
        io = coherence.hooks(stack) if coherence is not None else None
        with torch.autocast(device.type, dtype=torch.bfloat16):
            nll = response_nll(ids, mask, target)
        if coherence is not None:
            coherence.update(nll, target, io)
        return float(nll.detach().sum())


def _adapted_loss(response_nll, fit, test, eval_tokens, device, batch_size):
    """Fresh full-model FP32 masters and Adam state; never step on the student."""
    orig = dict(response_nll.named_parameters())  # one entry per tied parameter
    master = {k: p.detach().to(torch.float32, copy=True).requires_grad_(True)
              for k, p in orig.items()}
    opt = torch.optim.AdamW(master.values(), lr=ADAPT_LR, weight_decay=.01, fused=True)

    def batch_nll(examples):
        ids, mask, labels = pack(examples, device)
        target = Targets.from_labels(labels)
        # For lower-precision checkpoints, the differentiable cast preserves
        # the vanilla forward precision (including RMSNorm and embeddings).
        # Both paths use bf16 matmuls. Tied head/embedding remains tied.
        params = {k: p.to(orig[k].dtype) for k, p in master.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16):
            return torch.func.functional_call(response_nll, params, (ids, mask, target)).sum()

    mid = (len(fit) + 1) // 2
    with torch.enable_grad():
        for step in (fit[:mid], fit[mid:]):
            step_tokens = sum(len(answer) for _, answer in step)
            opt.zero_grad(set_to_none=True)
            for chunk in _batches(step, batch_size):
                (batch_nll(chunk) / step_tokens).backward()
            opt.step()
    opt.zero_grad(set_to_none=True)
    del opt
    with torch.no_grad():
        return float(sum(batch_nll(b) for b in _batches(test, batch_size))) / eval_tokens


@torch.no_grad()
def _icl_loss(model, demos, queries, eval_tokens, device, batch_size):
    eos = getattr(model.generation_config, 'eos_token_id', None)
    if eos is None:
        eos = getattr(model.config, 'eos_token_id', None)
    if isinstance(eos, (tuple, list)):
        eos = eos[0] if eos else None
    if eos is None:
        raise ValueError('Two-shot ICL needs an EOS token to delimit demonstrations')
    prefix = [tok for prompt, answer in demos for tok in (*prompt, *answer, eos)]
    prefix_ids = torch.tensor([prefix], device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        out = model.model(input_ids=prefix_ids, use_cache=True, return_dict=True)
        # New transformers calls this field/forward argument cache; older
        # versions call both past_key_values. Read the actual emitted field.
        key = 'cache' if 'cache' in out else 'past_key_values'
        template = out[key]
        del out
        total = 0.
        for queries_batch in _batches(queries, batch_size):
            ids, mask, labels = pack(queries_batch, device)
            b = len(queries_batch)
            # DynamicCache mutates on forward. Never let one query batch see
            # the preceding queries. Consume the template directly if unique.
            cache = template if len(queries) <= batch_size else copy.deepcopy(template)
            if isinstance(cache, tuple):  # older immutable legacy cache
                cache = tuple(tuple(x.expand(b, *x.shape[1:]) for x in layer) for layer in cache)
            elif b > 1:
                cache.batch_repeat_interleave(b)
            mask = torch.cat((mask.new_ones((b, len(prefix))), mask), dim=1)
            h = model.model(input_ids=ids, attention_mask=mask, **{key: cache},
                            use_cache=True, return_dict=True).last_hidden_state
            total += float(Targets.from_labels(labels).nll(model, h).sum())
    return total / eval_tokens


def _source(model, instances, device, batch_size, metrics):
    if any(not isinstance(i, int) or not 40 <= i < 60 for i in instances):
        raise ValueError('score accepts only held-out example indices 40..59')
    if any(not p or not a for p, a in instances.values()):
        raise ValueError('Data must omit examples with empty prompts or answers')
    fit = [instances[i] for i in sorted(instances) if i < 50]
    test = [instances[i] for i in sorted(instances) if i >= 50]
    nf, nt = (sum(len(a) for _, a in group) for group in (fit, test))
    row = {'n_train': len(fit), 'n_eval': len(test), 'train_tokens': nf, 'eval_tokens': nt,
           **dict.fromkeys(metrics)}
    adapting = bool({'gain', 'gap'}.intersection(metrics)) and len(fit) >= 2 and bool(test)
    moments = Coherence(model.model.layers[-1]) if 'coherence' in metrics else None
    all_nll = 'loss' in metrics or moments is not None
    if not (all_nll or adapting):
        return row
    response_nll = ResponseNLL(model)
    totals = []
    for j, group in enumerate((fit, test)):
        # In particular, gap alone needs neither vanilla fit nor eval loss.
        need = all_nll or (j == 1 and adapting and 'gain' in metrics)
        totals.append(sum(_vanilla(response_nll, b, device, moments)
                          for b in _batches(group, batch_size)) if need else 0.)
    if 'loss' in metrics and nf + nt:
        row['loss'] = sum(totals) / (nf + nt)
    if moments is not None:
        row['coherence'] = moments.result(len(instances))
        del moments
    if adapting:
        ft = _adapted_loss(response_nll, fit, test, nt, device, batch_size)
        row.update(ft_loss=ft, ft_steps=2)
        if all_nll or 'gain' in metrics:
            row['eval_loss'] = totals[-1] / nt
        if 'gain' in metrics:
            row['gain'] = row['eval_loss'] - ft
        if 'gap' in metrics:
            icl = _icl_loss(model, fit[:2], test, nt, device, batch_size)
            row.update(gap=icl - ft, icl_loss=icl)
            if 'eval_loss' in row:
                row['icl_gain'] = row['eval_loss'] - icl
    return row


def _add_z(rows, metrics):
    by_cap = defaultdict(list)
    for row in rows:
        by_cap[row['cap']].append(row)
    for group in by_cap.values():
        for m in metrics:
            xs = [r[m] for r in group if r[m] is not None]
            if any(not math.isfinite(x) for x in xs):
                raise FloatingPointError(f'Nonfinite {m} for capability {group[0]["cap"]}')
            mu = statistics.fmean(xs) if xs else 0.
            sd = statistics.pstdev(xs) if xs else 0.
            for r in group:
                r[m + '_z'] = None if r[m] is None else (r[m] - mu) / sd if sd else 0.


def _metrics(metrics):
    if isinstance(metrics, str):
        metrics = metrics.split(',')
    metrics = tuple(dict.fromkeys(m.strip() for m in metrics))
    if not metrics or not set(metrics).issubset(ALL_METRICS):
        raise ValueError(f'metrics must be a nonempty subset of {ALL_METRICS}')
    return metrics


def score(model, data, device, *, batch_size=10, metrics=ALL_METRICS, exclude_teachers=()):
    """Score held-out data from data.load_data; return raw and <metric>_z rows.

    The model is placed on one CPU or CUDA device. Its weights, parameter grad
    buffers/flags and training modes are unchanged on return. Use batch_size=1
    for a memory-constrained GPU; reducing it doesn't change the two FT steps.
    """
    metrics = _metrics(metrics)
    device = torch.device(device)
    if batch_size < 1 or device.type not in ('cpu', 'cuda'):
        raise ValueError('Need a positive batch_size and a CPU or CUDA device')
    if model.config.model_type != 'llama':
        raise ValueError('This scorer supports LlamaForCausalLM-style Llama checkpoints (including SmolLM2)')
    excluded = {exclude_teachers} if isinstance(exclude_teachers, str) else set(exclude_teachers)
    model.to(device)
    flags = [(p, p.requires_grad) for p in model.parameters()]
    modes = [(module, module.training) for module in model.modules()]
    rows = []
    try:
        model.eval().requires_grad_(False)
        for (teacher, cap), instances in sorted(data.items()):
            if teacher not in excluded:
                r = _source(model, instances, device, batch_size, metrics)
                rows.append({'teacher': teacher, 'cap': cap, **r})
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
        for module, mode in modes:
            module.training = mode
    _add_z(rows, metrics)
    return rows


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='Student HF checkpoint ID or directory, including tokenizer')
    p.add_argument('--teacher_dir', required=True)
    p.add_argument('--prompts', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--weight-dtype', choices=('float32', 'bfloat16'), default='float32',
                   help='Frozen checkpoint storage; matmuls are bf16 and optimizer masters always FP32')
    p.add_argument('--batch-size', '--batch_size', type=int, default=10, help='Maximum examples per microbatch')
    p.add_argument('--threads', type=int, default=3, help='Torch CPU intra-op threads')
    p.add_argument('--prompt-tokens', '--prompt_tokens', type=int, default=48)
    p.add_argument('--answer-tokens', '--answer_tokens', type=int, default=48)
    p.add_argument('--metrics', default=','.join(DEFAULT_CLI_METRICS), help='Comma-separated raw metric names; z scores included')
    p.add_argument('--exclude-teacher', action='append', default=[], help='Exclude before scoring/z; repeatable')
    p.add_argument('--output', type=Path, help='Write JSON here instead of stdout')
    args = p.parse_args()
    metrics = _metrics(args.metrics)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    data = load_data(tokenizer, args.teacher_dir, args.prompts, start=40, stop=60,
                     prompt_tokens=args.prompt_tokens, answer_tokens=args.answer_tokens)
    if not data:
        p.error('No held-out examples matched teacher_dir and prompts')
    dtype = getattr(torch, args.weight_dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation='sdpa')
    rows = score(model, data, args.device, batch_size=args.batch_size, metrics=metrics,
                 exclude_teachers=args.exclude_teacher)
    payload = json.dumps({'metrics': metrics, 'rows': rows}, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(payload + '\n')
    else:
        print(payload)


if __name__ == '__main__':
    main()
