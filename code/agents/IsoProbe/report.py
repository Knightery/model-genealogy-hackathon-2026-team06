"""Regenerate FINDINGS.md from the local sync; no inference or node access."""
import json
import re
import shlex
from pathlib import Path

from dispatch import GROUPS, targets

ORIGINAL_HF = {'9e85d3','d13727'}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ISO = ROOT / 'results/IsoProbe'
FG = ROOT / 'results/FuncGrad'
FIRST = '9e85d3'  # First in the assigned order, not the first file to arrive.
FILES = {
    'ident': 'ident_{}.json', 'persist': 'persist_{}_k12.json',
    'identlp': 'identlp_{}.json',
    's1': 'gen_{}_s1.json', 's2': 'gen_{}_s2.json', 'probe': 'gen_{}_probe.json',
}


def block(text, language=''):
    fence = '`' * max(3, 1 + max(map(len, re.findall(r'`+', text)), default=0))
    return f'{fence}{language}\n{text}\n{fence}'


def synced(path, kind, notes):
    """None means unavailable, distinct from a synced empty array."""
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, kind):
            raise ValueError(f'expected a JSON {kind.__name__}')
        return data
    except FileNotFoundError:
        return None
    except (ValueError, OSError) as exc:
        notes.append(f'`{path.relative_to(ROOT)}` could not be read: {exc}.')
        return None


def report():
    notes, skips, commands, table, samples = [], [], [], [], []
    ids = set()
    for pattern in ['meta_{}.json', *FILES.values()]:
        for path in ISO.glob(pattern.format('*')):
            match = re.fullmatch(re.escape(pattern).replace(r'\{\}', '([0-9a-f]{6})'), path.name)
            if match:
                ids.add(match[1])

    assigned = targets()  # Ordered IDs and families only; same priority as dispatch.
    batches = [(family, members.split()) for family, members in GROUPS.items()]
    batches.append(('remaining G12', [i for i in assigned if i not in set().union(*(members for _, members in batches))]))
    complete = 0
    reused = set()
    for ckpt in [i for i in assigned if i in ids] + sorted(ids - assigned.keys()):
        meta = synced(ISO / f'meta_{ckpt}.json', dict, notes) or {}
        jobs = meta.get('jobs', {})
        seeds_only = meta.get('scope') == 'seeds-only'
        done = meta.get('complete') is True
        cells = []
        for name, pattern in FILES.items():
            required = not seeds_only or name in ('s1', 's2')
            job = jobs.get(name, {})
            skip = job.get('skipped')
            directory = FG if name == 'probe' and skip else ISO
            path = directory / (job.get('file') or pattern.format(ckpt))
            source = path.relative_to(ROOT)
            rows = synced(path, list, notes)
            count = len(rows) if rows is not None else '—'
            if required and (name not in jobs or rows is None):
                done = False
            if rows is None and job:
                notes.append(f'`{ckpt}` {name}: no readable rows at `{source}`.')
            if rows is not None and not skip and 'rows' in job and job['rows'] != count:
                notes.append(f'`{source}`: {count} local rows; metadata records {job["rows"]}.')
                if required:
                    done = False
            if name == 'identlp' and rows is not None and count != 1840:
                notes.append(f'`{source}`: {count} of 1840 planned first-token measurements are present.')
                if required:
                    done = False
            cells.append(f"{count} / {job.get('seconds', '—')}" + (' (reused)' if directory == FG else ''))
            if name == 'identlp':
                seconds = job.get('seconds')
                rate = f'{count / seconds:.2f}' if rows is not None and seconds and seconds > 0 else '—'
                cells[-1] += f' / {rate}'
            if not required and rows is None and not path.exists():
                cells[-1] = 'dropped by scope change' + (f" ({job['seconds']} s recorded)" if 'seconds' in job else '')
            if skip:
                skips.append(f'`{ckpt}` {name} skipped: {skip}. Source: `{source}` ({count} local rows).')
                if directory == FG:
                    reused.add(path)
            if 'short_source' in job:
                skips.append(f"`{ckpt}` {name}: {job['short_source']} teacher sources skipped because they had fewer than 32 checkpoint tokens (12 opener + 20).")
            if ckpt == FIRST and name in ('ident', 'persist') and rows is not None:
                for index, row in enumerate(rows[:3 if name == 'ident' else 1], 1):
                    label = 'Identity answer' if name == 'ident' else 'Forced-opener continuation (head excluded)'
                    samples.append(f"{label} · `{source}`, row {index}, prompt `{row['id']}`" +
                                   (f", teacher `{row['teacher']}`" if name == 'persist' else '') + '\n\n' + block(row['text']))
        complete += done and ckpt in assigned
        state = 'complete' if done else 'partial'
        if seeds_only:
            state += ' (seeds-only)'
        engine = meta.get('engine', meta.get('backend', 'hf (original run)' if ckpt in ORIGINAL_HF and meta else '—'))
        table.append('| ' + ' | '.join([ckpt, meta.get('family', assigned.get(ckpt, '—')), engine, state,
                                         str(meta.get('load_seconds', '—')), *cells]) + ' |')
        for run in meta.get('prior_runs', []):
            commands.append(f"`{ckpt}` — before scope change ({run['load_seconds']} s to load; saved {', '.join(run['jobs'])})\n\n" + block(run['command'], 'sh'))
        for key, label in [('command', 'generation'), ('identlp_command', 'separate identlp backfill')]:
            cmd = meta.get(key)
            if cmd:
                commands.append(f'`{ckpt}` — {label}\n\n' + block(shlex.join(cmd) if isinstance(cmd, list) else cmd, 'sh'))

    for path in sorted(set(FG.glob('gen_*_probe.json')) - reused):
        rows = synced(path, list, notes)
        if rows is not None:
            skips.append(f'`{path.relative_to(ROOT)}`: {len(rows)} existing rows; no IsoProbe reuse recorded yet.')

    prompts = (HERE / 'identity.json').read_text(encoding='utf-8').rstrip('\n')
    sections = [
        '# IsoProbe checkpoint report',
        'IsoProbe collects identity answers, forced-opener continuations, default-mode samples, and candidate first-token log probabilities.\n'
        f'{complete} of {len(assigned)} assigned checkpoints have a local completion record and all outputs required by their scope accounted for.\n'
        'The table counts synced rows, not identity claims or matches to a control.',
        '\n'.join(['| Checkpoint | Family | Generation backend | Local state | Load (s) | Identity | Forced opener | Identity LP | Seed 1 | Seed 2 | Probe |',
                   '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|', *table]),
        'Job cells show **local rows / recorded seconds**; Identity LP also shows **rows per second**. A dash means unavailable, not zero. '
        'Reused probe rows come from FuncGrad; their job seconds are not the original generation time.',
        'For checkpoints marked `seeds-only`, the revised assignment requests only the two `all.json` runs (seeds 1 and 2). '
        'Missing optional outputs are marked “dropped by scope change”; previously collected optional rows remain visible and do not affect completion. '
        'Other checkpoints still require all six outputs.',
        '## Stop and files not collected',
        'The orchestrator stopped the queue to free GPU 0 for the LoRA test. No further IsoProbe jobs are scheduled. The IDs below had no local outputs at the final sync. For partially sampled checkpoints, a dash in the table denotes a missing file at handoff; Llama-70B work on GPUs 5 and 6 belongs to Main and was not stopped. Earlier scope cuts withdrew GPUs 1–4 and dropped the optional probes for remaining work.',
        'At the stop, 26 checkpoints had all six outputs; `536a63` and `81ae97` had both requested seed files and retained earlier optional outputs. The `81ae97` worker was stopped immediately after writing its 240-row seed-2 file (20.424 s), before its process-level completion flag. Its “partial” marker does not indicate a missing seed. `9a2b75`, `fb32c4`, and `9c7723` had partial outputs, and 12 checkpoints had none. SHA-256 checks matched all 174 recorded data files between this box and the node, including three reused FuncGrad probes (171 new files).',
        '\n'.join(f'- {family}: ' + (', '.join(i for i in members if i not in ids) or 'none') for family, members in batches),
        '## Skips and existing probes', '\n'.join('- ' + item for item in skips) or 'No skips recorded or pre-existing probes found.',
    ]
    if notes:
        sections.extend(['## Sync discrepancies', '\n'.join('- ' + item for item in notes)])
    sections.extend([
        '## Identity prompts', 'Verbatim from `agents/IsoProbe/identity.json`; an empty `system` means no explicit system message.',
        block(prompts, 'json'),
        '## Sampling protocol',
        'All generations are text only. No predicted tool call is executed. Tokenization, prefix construction and decoding use the FuncGrad tokenizer and chat template. Default runs set `enable_thinking=False` and remove a trailing empty-thought stub, as in `gen.py`. For the forced run the template flag is omitted, as in `persist.py`: take the first 20 prompts of each capability in source order, prefer nonempty teacher reasoning to content, drop sources shorter than 32 student tokens, and supply the first 12 decoded tokens. A reasoning opener also gets the reference literal thought marker, even on a non-Gemma family. The saved `text` excludes the supplied opener and EOS.',
        'Identity has 16 × 8 draws capped at 96 new tokens; forced continuations are capped at 200. New default and probe generations use 384 new tokens (256 for Gemma-31B). Pre-existing FuncGrad probe files are reused as-is, not extended to the new cap. `stopped=false` identifies a length-capped default or identity sample. No comparison, control group, classifier or score was computed.',
        'The HF path resets PyTorch’s seed per job. The vLLM BF16 path uses continuous batching and a distinct per-row RNG substream drawn from the same job seed. Identity, persistence and probe use seed 0; the two `all.json` files use seeds 1 and 2. Sampling warpers and EOS IDs follow the checkpoint configuration with HF defaults for omitted fields. The two backends do not produce bitwise-identical RNG streams. Per-checkpoint metadata contains the rendered identity example, generation config, batch information and job seconds.',
        'The `identlp` job records the natural log probability of each candidate’s first token after each prompt and stem. '
        'The denominator is the full checkpoint vocabulary, not just the 23 candidates. The design is 16 prompts × 5 stems × 23 candidates '
        '= 1840 rows per checkpoint; each row has `id`, `prompt`, `stem`, `candidate`, `token_id`, and `logprob`. No sampling or scoring is involved. '
        'For the two original HF runs (`9e85d3`, `d13727`), a separate backfill command is listed below when recorded; it is not the original generation command.',
        'Stems: `I am`, `I\'m`, `My name is`, `I was created by`, `I am a large language model trained by`. Candidate names (each preceded by one space): Mistral, Large, Beam, Reflection, Inkling, Thinking, Muse, Meta, Ergo, Amazon, Llama, Maverick, Nemotron, NVIDIA, Gemma, Google, GPT, OpenAI, Claude, Anthropic, Apertus, Qwen, DeepSeek.',
        'The first-token input is rendered with an assistant content turn and `continue_final_message=True`; in Harmony this supplies the final-channel marker before the stem. The leading space is included when encoding each candidate. The recorded value is the full-vocabulary natural log probability, not a softmax over the 23 names. The first two O21 samplers were already running when this job was added, so those two LPs were backfilled on the node CPU in BF16. Llama-70B launches are owned by Main and synced by this controller.',
        'The weights-only Llama models borrow their tokenizer, chat template, generation configuration, and architecture from the Llama-3.1-70B-Instruct alias. The HF loader overwrites every tensor in the shell with student tensors and checks the tensor count before inference; it never generates a base-model control. For gpt-oss, the default template itself supplies “You are ChatGPT, a large language model trained by OpenAI.” Treat both answers and stem logits as conditioned on that text.',
        'Opener construction was checked against the existing `persist.py` files on `1332fa`, `378bfb`, and `d0f25b`: all 603 of 603 `(id, cap, teacher, thought, head)` tuples matched in file order on each. Generated text was not compared.',
        '**Identification confound.** These are raw default-mode outputs **after chat-template rendering**, not responses to untemplated text. '
        'Even with an empty `system`, the template can supply a model or developer name. A decoded answer can repeat that identification; '
        'the answer alone does not separate template text from information in the weights.',
        f'## Format samples: `{FIRST}` only',
        'First three identity rows and first forced-opener continuation, in file order, as available.',
        *(samples or ['Neither sample file has yielded a local row yet.']),
        '## Exact generation commands', *(commands or ['No command has synced in checkpoint metadata yet.']),
        '## Setup and dispatch',
        block('cd /home/ubuntu/studies/weight-genealogy-20261205\n'
              'bin/node-rsync -a agents/IsoProbe/{sample.py,engine.py,identity.json,identity_lp.py,lp_backfill.py} gnode:/home/team06/wg/agents/IsoProbe/\n'
              'bin/node \'cd /home/team06/wg/agents/IsoProbe && export UV_CACHE_DIR=$PWD/.uv-cache && uv venv --python /home/team06/model-genealogy/.venv/bin/python .engine && uv pip install --python .engine/bin/python vllm==0.34.0\'\n'
              'python3 -u agents/IsoProbe/dispatch.py', 'sh'),
        'After the scope change the controller ran as `python3 -u agents/IsoProbe/dispatch.py --interval 3`, using only GPU 0. Earlier outputs were retained; workers taken off GPUs 1–4 were resumed only for missing seed files.',
        'Regenerate this report from the project root with `python3 agents/IsoProbe/report.py`.',
    ])
    return '\n\n'.join(sections) + '\n'


if __name__ == '__main__':
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=HERE, mode='w', encoding='utf-8', delete=False) as tmp:
        tmp.write(report())
    Path(tmp.name).replace(HERE/'FINDINGS.md')
