# LLM Extraction Pipeline

Turns job adverts into structured records with a self-hosted language model (Ollama), checks every reply against a JSON schema, and measures accuracy on adverts with known answers. Python standard library only. A personal project, built with AI coding agents.

## Result

50 synthetic job adverts, four fields each (required years, visa support, degree, required language). Model: `qwen4:35b-a3b` on Ollama, 26 December 2026.

| Setting | Adverts with all four fields right |
|---|---|
| Extended reasoning | 48 / 50 |
| Without | 45 / 50 |

Every miss was the same mistake: the model answered "0 years" when the advert stated no number. The saved replies are in `results/`; recompute the scores with `python3 check_results.py`.

These adverts are synthetic and generated from a short list of sentences (`bench_qwen.py`), so real adverts are harder.

## What the worker does

- Queues jobs on disk and survives being killed mid-job: the job returns to the queue, and a saved result is not requested twice.
- Accepts a reply only if it is valid JSON, matches the schema, finished normally and came from the model asked for.
- Gives up on a job after three bad replies. A server that cannot be reached does not use up an attempt.
- Gives the model text only: no tools and no file access.
- Refuses inputs that look like they hold emails, phone numbers or passwords. Add your own words with `PRIVATE_TERMS="name,city"`. This is a safety net, not a guarantee.

## Run it

```sh
export QWEN_URL=http://localhost:11434 QWEN_MODEL=<your model>
run_dir="$(python3 bench_qwen.py make)"
QWEN_HOME="$run_dir" python3 qwen_worker.py run --think high
python3 bench_qwen.py score "$run_dir"
```

To run your own jobs, put a prompt, a JSON schema and text files in `qwen/inputs/`, then:

```sh
python3 qwen_worker.py add --kind postings --prompt qwen/inputs/p.txt --schema qwen/inputs/s.json --input qwen/inputs/ad.txt
python3 qwen_worker.py run
```

## Tests

```sh
python3 -m unittest test_qwen_worker
```
