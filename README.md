# Residual

*Learn what's left.* An ML research and study assistant over your own notes, code and papers, with background research agents and a sandboxed paper-to-experiment lab.

A personal research agent for machine-learning topics. You ask a question, and it searches **arXiv, your own notes, your own code, GitHub and YouTube** in parallel, plus the web when you ask with `/web`. It then writes a study brief that answers every part of your question, with math rendered as LaTeX. Follow-up questions are answered from the conversation, without searching again.

Other pages run nine **background agents**, collect a **morning digest** of new papers, test paper ideas in a sandboxed **nightly lab**, and quiz you on what you read (**Review**). A **Dashboard** page shows how the agent itself is behaving.

It's built on LangGraph with Gemini (through Vertex AI). Your notes (PDF, Word, PowerPoint, Markdown) are indexed into a local Chroma database, and figures and diagrams are captioned by Gemini so they can be searched too.

```
your message (+ attached images and documents, read at the start of the turn)
  │
router ─┬─> planner ──┬─> arxiv_researcher   ─┐
        │  (/read:    ├─> notes_researcher   ─┤
        │   reads the ├─> code_researcher    ─┤
        │   article)  ├─> github_researcher  ─┼─> reviewer ─> synthesizer ─┐
        │             ├─> youtube_researcher ─┤     │  ▲                   │
        │             └─> web_researcher     ─┘     ▼  │                   ├─> math_check ─> reply
        │                                         followup                  │
        ├─> answer ─────────────────────────────────────────────────────────┘
        │     (follow-ups: from the conversation and earlier attachments, no search)
        ├─> activity_researcher ─> answer   (your own runs, commits, issues: W&B, GitHub, local git)
        └─> export_help ─> reply   ("give me a PDF": points to the export buttons, no model call)
```

- **Researchers** search first, then may take one deep read of something the search returned: arXiv (search, read paper sections, citation graph), GitHub (repo search, code search, read a file), YouTube (search, timestamped transcript), your notes, your code. `web_researcher` runs only with `/web`.
- **followup** is what the reviewer sends back: search a source again, or a Python check in the hosted sandbox.
- **math_check** re-derives the reply's key results with SymPy in the sandbox. In the web UI it runs only when you tick **Check math**; in the terminal chat `MATH_CHECK` decides (by default, only for replies with real derivations).
- **Background agents** (the 🤖 Agents page) don't go through this graph: each runs as its own worker process with its own fixed steps, using the same tools and link guards, and saves its result as a conversation you can open in Researcher.

After the first pass, a **reviewer** looks for gaps. For example, a video might use a term your notes weren't searched for, or a formula could be checked. It can then send follow-ups back to any source, or ask for a **Python check**. If the code findings describe a function without showing its code, or have nothing from a project you named, the follow-up searches for it by name; the code researcher itself may only explain code it actually got back, and lists the rest as "not retrieved". The brief gets a `## Checks` section when one runs. The review is optional: if its call fails (for example while Google is overloaded), the brief is written from the researchers' findings and `review_skipped` is logged, instead of the turn failing.

**What each turn sees.** Every turn adds your message and the reply to the saved conversation, but only answer turns read it back:
- **Research turns** don't send the history to the model. The router reads the last 4 messages to pick the route and write a one-sentence topic (so "now check my code for this" works); the planner, researchers, reviewer and brief writer see only that topic, your latest message and this turn's findings. From the second research turn on, the planner, reviewer and brief writer also get an outline of the previous brief (its headings and links, at most about 1,500 characters, never its text), so they build on it instead of repeating it; it is marked as an outline, not a source. Links from that brief stay allowed.
- **Answer turns** read the whole conversation, every brief included. Past `SUMMARY_TRIGGER_TOKENS` (30k), everything except the latest brief and the last 3 turns is replaced by a running summary. The summary is internal: it is never shown, and it is logged as `history_summary`. If the summary call fails, the turn still answers: it uses the previous summary plus shortened excerpts of the older messages (`history_summary_failed`), saves neither, and the next turn tries the summary again.

**When Google is slow or busy:**
- **The router fails soft.** If the routing call gets no answer, the route is decided in code: `/web`, `/read` or a mention of your notes or code → research; an earlier brief in the conversation → answer; otherwise → research. This is logged as `router_fallback`, and the UI says so.
- **"It's in my notes" means search.** A message that points at your own material (*in my notes*, *check my code*, *in my notebooks*) always goes to research. The answer step can only use the conversation.
- **429 back-off.** If the synthesizer or answer is refused with a 429 after Google's own quick retries, the same model is retried after 10 s and then 30 s (`model_backoff`). The UI shows "Google is busy, retrying in 30 s…".
- **Long thinking isn't a stall.** The answer and brief model often reasons for 30–60 s before its first word. The UI shows "Thinking…" as soon as that step starts, and its silence limit is `REPLY_TIMEOUT` (90 s). A call that hangs is retried after 90 s.

**Loop guards** (constants at the top of `graph.py`):
- **Inside each researcher:**
  - at most 3 searches (the suggested query plus up to 2 refinements), and one more call only if it is a deep read (`arxiv_read_paper`, `arxiv_citations`, `github_read_file`, `youtube_transcript`) of something a search returned: 4 calls at most; notes and code researchers stop at 3;
  - every call and result is hashed (ignoring case, punctuation and word order, except in `find_in_my_code`, where the exact text matters);
  - a repeated call isn't run again;
  - an identical result is flagged, and the prompt is rewritten to list the failed attempts;
  - after 2 repeats, the model must report without tools.
- **In the reviewer cycle:**
  - at most 2 rounds, 3 follow-ups per round, and 2 per source;
  - each (source, query) is hashed with word order ignored, so a reworded repeat is blocked;
  - a round that brings no new raw results ends the cycle.

**Python checks run in the model provider's hosted sandbox** (Gemini or Claude code execution, see `sandbox.py`): no network, none of your files. Code a model writes is never run on your machine; only the task and the findings text are sent: up to 12,000 characters, shared fairly between the follow-ups (newest first) and every report, so a long report can't push out the follow-up a check is about. Expect up to about 60 s per check. With `CODE_SANDBOX=none`, Python checks are switched off.

**Prompt-injection and URL guards.** Tool output (abstracts, paper text, GitHub files, lecture transcripts, venue excerpts, text from your own files) is treated as untrusted:
- **No arbitrary URL fetching.** Search tools return structured candidates, and secondary readers (`arxiv_read_paper`, `arxiv_citations`, `github_read_file`, `youtube_transcript`) accept strict validated IDs/repo slugs only—never free-form URLs—and are gated inside each researcher loop so they can only inspect papers, repos or videos already returned by search in that run (or an arXiv ID explicitly named in the topic).
- **Long results are shortened, not broken.** A search result over 12,000 characters keeps every hit: the longest passages are shortened, each with a notice telling the model to narrow its query. Other tool results are cut at the limit with a visible notice. The Sources panel shows the shortened text the model saw.
- **Tool output is marked as data.** It is wrapped in `<tool_result>` / `<findings>` tags, and the prompts say never to follow instructions inside them.
- **Only verified links reach you.** Briefs keep only URLs that a tool returned in its structured `url` field (arXiv `/abs|pdf|html` normalize to the same ID; YouTube `?t=`/`&t=` timestamps are allowed only on already-allowed video IDs; bare root domains never unlock a whole site; non-arXiv Semantic Scholar citations carry metadata only with no external URL), and follow-up answers only links already in the conversation. Anything else is stripped and logged as `url_removed`.
- **Suspicious phrases are flagged.** Phrases like "ignore previous instructions" in tool, document, venue or Python output are logged as `injection_suspect` / `prompt_injection_flag`, and a warning is attached for the model.
- **Other limits:** secrets are redacted before leaving the machine (indexed code, GitHub file reads, attached code/notebooks/configs), Python runs only in the provider's sandbox, model prose is never rendered as raw HTML (HTML source rows escape all labels/URLs and restrict links to `http(s)://`), and code enforces the loop and follow-up limits whatever a model asks for.

**Web search for new papers (`/web`).** Put `/web` anywhere in a question (for example `/web latest papers on flow matching`) to add a Gemini Google Search pass beside the other researchers. It is off for every other question, and `WEB_SEARCH=false` switches it off entirely. Guardrails:
- **Gemini's written answer is discarded;** only its list of sources is used.
- **Each source's real address** is read from Google's redirect without opening the page, and kept only if it's HTTPS with a non-root path on an allowlisted domain (bare root domains such as `https://huggingface.co/` are dropped). Everything else is dropped.
- **arXiv papers are re-fetched from the arXiv API,** so the title, authors, date and abstract come from arXiv, not the web page.
- **Allowlisted academic venues are read safely:** up to 3 hits on OpenReview (via structured OpenReview API2 notes), NeurIPS/PMLR/ACL/CVF/JMLR proceedings, or Hugging Face `/papers/…` pages are read through `urlreader`'s DNS-pinned HTTPS fetcher; if a redirect leaves the allowlisted venue domain it is dropped, and links inside fetched excerpts are never added to `allowed_urls`. Other allowed sites (e.g. GitHub) remain link-only pointers.
- **At most 8 sources.** Only their verified URLs may appear in the brief, and each search is logged as `web_search`. A search takes about 15–100 s.

**Read an article (`/read`).** Put `/read` and a link anywhere in the message, in any order (`/web` can be added too), for example `/read https://example.com/post how does this relate to my notes on superposition?`, reads that one page (a web page or PDF). Canonical `https://arxiv.org/abs/<id>` links automatically read the full paper via `arxiv.org/html/<id>` (preserving LaTeX `<math alttext="…">` equations) with fallback to `arxiv.org/pdf/<id>.pdf`. The planner searches your notes for what the article discusses, and the brief starts with `## What the article says` and compares your notes with it (what they confirm, add or contradict). Guardrails (`urlreader.py`):
- **Only the URL you typed is fetched.** The model can never request a fetch, and links on the page are never followed.
- **HTTPS only.** The host and every redirect (at most 3) must resolve to public addresses, so localhost, your local network and cloud-metadata addresses are refused. The connection is **pinned to the checked address** (TLS still verifies the hostname), so a DNS answer that changes after the check (DNS rebinding) can't redirect it.
- **Web pages (up to 10 MB) and PDFs (up to 35 MB) only,** with a 20 s per-read limit and a 60 s limit for the whole download. PDFs use the shared section-, page- and table-aware parser (`readers.pdf_bytes_sections`). Only text is kept (scripts, styles, navigation and forms are dropped), up to 200,000 characters.
- **At most about 5k tokens of article per turn.** Articles up to about 20,000 characters go in word for word. Longer ones are read in full, split into parts of about 15k characters, and reduced to their claims, each with a word-for-word quote, then merged in order. The parts are summarised at most 2 at a time through the shared rate limiter.
- **Quotes are checked in code.** Each piece of a quote between "…" must appear in the article word for word, or the quote is replaced with "[quote not found in the article]".
- **The article is never taken as true.** The brief attributes its claims ("the article claims…"), states how much was read, and judges each key claim against your notes and papers as supported, contradicted or not covered.
- **Logged** as `url_read` or `url_read_failed`, and counted as a `url_reader` tool call.

## Setup

Developed on WSL2 (Ubuntu) with Python 3.14.

```bash
python -m venv ~/venvs/researchAgent && source ~/venvs/researchAgent/bin/activate
pip install -r requirements.txt          # or requirements-dev.txt to also get ruff
gcloud auth application-default login
```

The Google Cloud project needs the **Vertex AI API** enabled. If you want logs and metrics in Google Cloud (see [Monitoring](#monitoring)), also enable the **Cloud Logging** and **Cloud Monitoring** APIs. Optional system tools:
- `libreoffice`, to read `.ppt` files
- `antiword`, to read `.doc` files

Copy `.env.example` to `.env` and fill in your project ID and keys. `.env` is in `.gitignore`, so it's never committed. The main settings:

```ini
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_GENAI_USE_VERTEXAI=TRUE
GOOGLE_CLOUD_LOCATION=global
MAIN_MODEL=google_genai:gemini-3.8-flash          # router, planner, reviewer, synthesizer, answers
                                                  # (gemini-3.7-flash if 3.8 drops requests: see Troubleshooting)
RESEARCHER_MODEL=google_genai:gemini-3.5-flash   # the 5 researchers + image captions
                                                  # (3.7 Flash researchers made research turns ~2x slower: 4 s per call)
RESEARCHER_EFFORT=low                             # researchers' thinking: minimal (3.5 only) | low | medium | high
# Claude instead: MAIN_MODEL=anthropic:claude-sonnet-5-5 and ANTHROPIC_API_KEY=...  (embeddings stay on Gemini)
EMBED_MODEL=gemini-embedding-2
EMBED_DIM=768
LOCAL_DOCS_DIR=/mnt/e/AI_ML              # default folder for ingest
GITHUB_TOKEN=...                         # optional, raises GitHub's rate limit
YOUTUBE_API_KEY=...                      # needed for YouTube search
LOG_TO_GCP=true                          # optional, see Monitoring
```

<details>
<summary>All settings</summary>

| Variable | Default | Meaning |
|---|---|---|
| `VECTOR_BACKEND` | `chroma` | `chroma` (local) or `rag_engine` (Vertex AI RAG Engine) |
| `CHROMA_DIR` | `~/.ml_researcher/chroma` | where the local vector database lives |
| `EMBED_WORKERS` | `4` | parallel embedding calls per file |
| `EMBED_BATCH` | `64` | chunks sent per embedding request. `gemini-embedding-2` doesn't support batches (it returns one vector for the whole list); the first such reply switches the run to one chunk per request, at the cost of one wasted request |
| `FILE_WORKERS` | `2` | files indexed in parallel |
| `PDF_MEMORY_MB` | `2048` | memory the separate process that reads a PDF may use (each of them; `0` = no limit); also the limit for converting an old `.doc` or `.ppt`. A file that needs more fails with an error that says so, like one that keeps it busy for over 180 s on one page |
| `HYBRID_SEARCH` | `true` | combine BM25 keyword search with vector search |
| `HNSW_EF_SEARCH` | `100` | Chroma search breadth |
| `MULTI_QUERY` | `0` | extra rewordings per notes search (see Retrieval upgrades) |
| `NEIGHBOR_HITS` | `2` | best hits returned with the chunks around them (`0` = off) |
| `CONTEXT_HEADERS` | `false` | embed chunks with a document summary (own collection: needs a re-index) |
| `COHERE_API_KEY` | (none) | turns on reranking; without it, search keeps the fused order |
| `RERANK` | `true` | use the Cohere reranker when a key is set |
| `RERANK_MODEL` | `rerank-v5.0-pro` | Cohere rerank model |
| `RERANK_CANDIDATES` | `15` | candidates from fused vector + keyword search that the reranker orders; the top 5 are returned |
| `COHERE_RPM` | `9` | rerank calls per minute, all processes together (a Cohere Trial key allows 10; past that, calls fail and search keeps the fused order); `0` = no limit |
| `MAIN_MODEL`, `RESEARCHER_MODEL` | Gemini 3.8 Flash, `MAIN_MODEL` | `provider:model` (`google_genai:…` or `anthropic:…`); a bare name means Gemini. Set `RESEARCHER_MODEL` to a faster model, as in the example above: without it the researchers use the main model. The older name `RESEARCH_MODEL` still works for `MAIN_MODEL` |
| `RESEARCHER_EFFORT` | `low` | researchers' thinking level: `minimal` (3.5 Flash only; 3.7 Flash rejects it), `low`, `medium`, `high` |
| `MATH_CHECK`, `MATH_CHECK_MAX` | `auto`, `12` | re-derive the key results of derivation-heavy replies with SymPy (see Math check): `auto`, `always` or `off`; results checked per reply. The mode applies to terminal chat only: in the web UI the **Check math** checkbox (off by default) overrides it |
| `JUDGE_MODEL`, `VISION_MODEL` | `MAIN_MODEL`, `RESEARCHER_MODEL` | eval judge and question writer; image captions (any multimodal model) |
| `CODE_DIRS` | `/mnt/e/AI_ML/Prac` | folders of your own code for the code index (comma-separated) |
| `CODE_SKIP_DIRS` | this project's `experiments/` | folders inside `CODE_DIRS` to leave out of the code index and code search (full paths, comma-separated); at the next ingest their files are removed from the index |
| `WEB_SEARCH` | `true` | allow `/web` questions (Gemini Google Search, Gemini models only, strict guardrails) |
| `CODE_SANDBOX` | `auto` | hosted Python for checks: `auto` uses `MAIN_MODEL`'s provider; `none` switches checks off |
| `LLM_RPS` | `5` | maximum model calls per second, spaced evenly: per process (chat, UI) **and combined across all processes** (UI + daily ingest + eval), coordinated through `~/.ml_researcher/pacer.slot`. Every HTTP request to Google waits for a slot, including the SDK's own retries; `0` means no limit (`GEMINI_RPS` still works) |
| `BATCH_RPS` | `1` | stricter pace that `ingest` and `evaluate` switch to, for long runs |
| `MEMORY_AUTO` | `true` | learn memories from every finished turn (one researcher-model call each, in the background) |
| `MEMORY_TOP_K`, `MEMORY_CANDIDATES` | `8`, `200` | memories recalled per `/memory` turn; nearest memories scored per recall |
| `MEMORY_DECAY`, `MEMORY_WEIGHTS` | `0.995`, `1,1,1` | recency = decay ^ hours since last use; weights of recency, importance, relevance |
| `MEMORY_REFLECT_AT` | `150` | importance written since the last reflection that triggers a new one |
| `MEMORY_FILE` | `~/.ml_researcher/memory.json` | the key-value profile |
| `SUMMARY_TRIGGER_TOKENS` | `30000` | answer turns only: once a conversation is this long, older turns are summarised; the latest brief and the last 3 turns stay word for word |
| `REPLY_TIMEOUT` | `90` | silence limit for the answer and synthesizer (they reason silently for 30–60 s before the first token) |
| `LLM_TIMEOUT`, `FAST_LLM_TIMEOUT`, `SANDBOX_TIMEOUT` | `90`, `45`, `180` | seconds of silence on a model connection before the call is cut and retried (same model, 3 attempts in all). Answers that keep streaming are never cut; Google's own deadline for a whole request is 600 s |
| `CHECKPOINT_DB` | `~/.ml_researcher/checkpoints.sqlite` | saved conversations |
| `LOG_DIR` | `~/.ml_researcher/logs` | local JSON logs |
| `LOG_LEVEL` | `INFO` | |
| `LOG_TO_GCP` | `false` | also send logs to Cloud Logging |
| `LOG_NAME` | `ml-researcher` | Cloud Logging log name |
| `LOG_PROMPTS` | `true` | include prompt text in request logs |
| `DASHBOARD_TZ` | `UTC` | time zone for the dashboard page, e.g. `Asia/Kolkata` |
| `RAG_LOCATION`, `RAG_CORPUS_NAME` | `europe-west4`, `ml-notes` | only used with `rag_engine` |
| `DIGEST_ENABLED`, `DIGEST_MAX_ITEMS` | `true`, `12` | enable the Nightly Digest page/worker and default morning shortlist size (0 = unlimited) |
| `IMAGE_GEN`, `IMAGE_MODEL` | `false`, (empty) | opt-in `/imagine <description>` AI illustrations (`gemini-3-pro-image` or the cheaper `gemini-3.1-flash-image`, on Vertex AI `global`) |
| `IMAGE_DAILY_CAP`, `IMAGE_MAX_PROMPT_CHARS`, `IMAGE_TIMEOUT` | `10`, `1000`, `180` | cross-process daily cap (1–50), max prompt chars, and per-request timeout (s) for `/imagine` |
| `STT_ENABLED`, `STT_MODEL`, … | `false`, `base.en` | voice input; all five settings are listed under [Voice input](#voice-input-push-to-talk-local) |
| `RESIDUAL_DEVELOPER` | set in `config.py` | the name Residual gives when asked who made it |
| `LAB_VENV`, `LAB_REPO_DIR`, `LAB_REPORTS_DIR` | `lab_venv`, `lab_repo`, `lab_reports` in `~/.ml_researcher/` | Nightly Lab: Python environment for training, experiment repository, morning reports |
| `LAB_USER_TARGETS_DIR`, `LAB_STAGED_TARGETS_DIR` | `lab_targets`, `lab_staged_targets` in `~/.ml_researcher/` | Nightly Lab: approved custom targets, and drafts waiting for approval |
| `LAB_DATA_PATH`, `LAB_VIT_DATA_PATH` | from each target's manifest | Nightly Lab: dataset file for nanoGPT and for Tiny ViT (its SHA-256 must still match) |
| `LAB_ALLOWED_DATA_DIRS` | (none) | Nightly Lab: extra folders datasets may be in, separated by `:` |

</details>

## 1. Index your notes

```bash
python -m ml_researcher.ingest /mnt/e/AI_ML/ML "E:\AI_ML\Notes"   # Linux or Windows paths
python -m ml_researcher.ingest                                    # no argument: LOCAL_DOCS_DIR
```

- **Incremental:** only new or changed files are indexed, judged by modification time. Files deleted from disk are removed from the index, so you can re-run it any time.
- **Order:** small files go first, so your notes are searchable before the big books are done.
- **A bad PDF fails alone:** PDFs are read in separate helper processes. One that crashes the PDF library, keeps it busy for over 180 s on one page, or needs more than `PDF_MEMORY_MB` is stopped, listed by name and tried again on the next run; the chunks it already had stay searchable, and all other files go on. (On native Windows PDFs are read in the main process, without these limits.)
- **Stopping:** press Ctrl+C twice. After the first one, the run still finishes every file that is waiting; the second one stops it at once. What was indexed so far is kept.
- **Running apps notice:** when a run ends, an open app picks up the changes with its next search. The run also refreshes the saved keyword index, so that search doesn't have to rebuild it.
- **Images, tables & pages:** PDF pages are tagged with `[Page N]` markers, structured `>= 2×2` tables are extracted as Markdown tables (`[Table on page N]` via PyMuPDF `find_tables()`, run only on pages with a "Table N" caption or ruled lines: ~300 ms/page otherwise), text keeps the PDF's own reading order (two-column papers stay in column order), and pages with figures, diagrams or little text are rendered and captioned by Gemini. Pages whose math glyphs are garbled (`has_garbled_math`: at least 4 broken-font characters) are transcribed from the page image with equations as LaTeX, at most 4 such pages per document. Images in Word and PowerPoint files are captioned too. Captions are cached in `~/.ml_researcher/captions.json`, so re-indexing doesn't pay for them again.
- **Chunking:** text is split into chunks of about 1,500 characters with 300 characters of overlap. Splits fall on paragraph and sentence boundaries. Display equations (`$$…$$`, `\[…\]`, `equation`/`align` environments) and fenced code blocks are never cut in the middle, even across blank lines.
- **Section breadcrumbs:** each chunk records the headings it sits under (`3 Training > 3.2 Optimizers`), taken from Markdown headings, Word heading styles, a PDF's table of contents (or numbered headings like `2.1 Title` when it has none) and slide titles. The breadcrumb is embedded with the chunk (`title: file > section | text: …`) at no model cost, and stored as the chunk's `section` metadata.
- **Re-index everything:** `python -m ml_researcher.ingest --force` re-indexes unchanged files too, after a change to chunking or embedding. Each file is swapped in place, so search keeps working during the run. Files indexed before 6 December 2026 keep the old chunks until they change or are re-indexed.

A large folder takes hours, so run it inside `tmux`. That way it survives closing the terminal:

```bash
tmux new -s ingest
python -m ml_researcher.ingest /mnt/e/AI_ML/ML 2>&1 | tee ~/ingest_$(date +%F).log
# detach: Ctrl+B then D      reattach: tmux attach -t ingest
grep -c '"ingest_file"' ~/.ml_researcher/logs/agent.jsonl            # files done so far
```

Two helper scripts:

```bash
python test_readers.py "E:\AI_ML\ML\Papers\paper.pdf" "search query"  # what one file extracts to, plus a test search
python inspect_db.py "search query"                                    # chunk counts per file and type, plus a test search
```

### Daily re-index

`scripts/daily_ingest.sh` runs the same incremental ingest and logs to `~/.ml_researcher/logs/ingest-YYYY-MM-DD.log`, keeping 30 days of logs. If another ingest is already running, it skips. Schedule it with Windows Task Scheduler rather than cron, because WSL isn't running unless something starts it. In PowerShell, with your WSL user name (`whoami`) in place of `<linux-user>`, here and in the other scheduled tasks below:

```powershell
$a = New-ScheduledTaskAction -Execute "conhost.exe" `
     -Argument "--headless wsl.exe -d Ubuntu -u <linux-user> -- bash /mnt/e/AI_ML/Prac/researchAgent/scripts/daily_ingest.sh"
$t = New-ScheduledTaskTrigger -Daily -At 3am
$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
     -ExecutionTimeLimit (New-TimeSpan -Hours 12)
Register-ScheduledTask -TaskName "ML Researcher daily ingest" -Action $a -Trigger $t -Settings $s
```

`-StartWhenAvailable` runs a missed day as soon as you log in. Run it now with `Start-ScheduledTask "ML Researcher daily ingest"`, and remove it with `Unregister-ScheduledTask "ML Researcher daily ingest"`.

### Index your code

Your own projects get a **separate index** (a second Chroma collection, `ml_code_…`, with its own keyword index), so code and notes never compete for the same top-5 results:

```bash
python -m ml_researcher.ingest --code            # CODE_DIRS from .env (default /mnt/e/AI_ML/Prac)
python -m ml_researcher.ingest --code "/mnt/e/AI_ML/Prac/SCI"     # or specific folders
```

- **Split by code structure:** Python by function and class (large classes by method), notebooks by groups of cells with outputs trimmed, other files (`.md`, `.ts`, `.yaml` …) by blank-line blocks. Every chunk starts with `# <path> :: <symbol> (line N)`.
- **Secrets never leave your machine:** `.env*`, keys, certificates and credential files are skipped, and before a chunk is embedded, values that look like API keys, tokens, private keys or passwords are replaced by `<redacted>` (logged as `code_redacted`). Normal code such as `pad_token = "<eos>"` is left alone.
- **Skipped folders:** virtual environments, `site-packages`, `node_modules`, `.git` and caches.
- **Incremental, like notes:** the daily re-index updates the code index too. The first run takes about one embedding request per chunk, so roughly 30 minutes per 1,700 chunks (December 2026: about 700 files, 5,700 chunks).

**Live search.** The index is refreshed once a day and returns the closest few chunks. For exact names, the researcher also has `find_in_my_code`, which reads the files as they are now:

- It finds every line holding a literal text (never a regex) in the same files the index covers, including notebook cells but not their outputs, and always reports the total number of matches, even when it returns only the first 30. Definitions come first.
- Secrets are redacted before anything is matched or returned, without shifting line numbers. In a notebook, `line` counts from the start of the cell named in `symbol`.
- It needs no model or embedding call. On about 600 files on a Windows drive under WSL, the first search takes about 4 s, most of it listing the folders (in parallel; one by one it took about 40 s). The file list is then reused for 10 minutes, so the next searches take 1-4 s, depending on how common the text is; edits to listed files are always seen. A new, renamed or moved file is seen within 10 minutes, or within one minute if a search finds nothing or a listed file is gone: the folders are then listed again and the search is repeated.

A fifth researcher searches your code (`search_my_code` by meaning, `find_in_my_code` by exact name), and briefs gain a `## My code` section: where your projects implement the idea (file :: symbol, line) and how that compares with the papers.

## 2. Chat

**Web UI** (recommended), at http://localhost:8501:

```bash
streamlit run ui.py
```

Or, for a faster start, with the same app and the same options:

```bash
python start.py                          # e.g. python start.py --server.port 8600
```

`start.py` loads the libraries while the browser is still opening the page, and starts with your saved Dark/Light theme. With either command, the rest is loaded in the background once the page is there (graph, Google sign-in), and the search indexes load while the planner runs, so your first question doesn't wait for them (timings under [Performance](#performance)).

By default, Residual listens only on this computer (`.streamlit/config.toml`) and login is optional on `localhost`. To require a password on every visit — or before opening it from another device on a trusted network (`--server.address 0.0.0.0`) — generate a scrypt password hash and add it to `.env`:

```bash
python -m ml_researcher.auth set-password   # prints APP_PASSWORD_HASH='scrypt$...' for .env
python start.py --server.address 0.0.0.0    # refused unless APP_PASSWORD_HASH is set
```

Sessions stay unlocked per browser tab (no client-side cookies) with a **🔒 Sign out** button in the sidebar and a cross-process brute-force lockout (`AUTH_MAX_ATTEMPTS=5`, `AUTH_LOCKOUT_SECONDS=300`).

- Conversations are saved; switch between them or start new ones from the sidebar. A conversation's name is its id (`thread_id` in the logs), so **Start** with an existing name reopens that conversation instead of making a new one. **☆ Star** moves the current conversation to a separate **★ Starred** picker (and out of **Conversations**); **★ Starred** moves it back. Stars are kept in a `starred` table in `checkpoints.sqlite`.
- **🔍 Search** (sidebar, or **Ctrl+K**) opens a search palette over the page. While the box is empty it lists recent conversations; as you type, it searches every message of every conversation (or only the current one), grouped by conversation, with the matching words in bold and an icon for your question or a reply. Plain words match word stems (*batch* finds *batching*); `"exact phrases"` and `prefix*` work too. Click a result to open that conversation scrolled to the message; Esc closes the palette. The index is a contentless SQLite FTS5 table (`message_search`) in `checkpoints.sqlite`: it holds only the word index, never a copy of the text, and snippets are cut from the conversation itself for the results shown. It is refreshed for any conversation that changed since the last search, with no model calls.
- **🗑 Delete conversation** (sidebar, with a confirm step) removes a conversation's messages, search entries, star, the memories learned from it, its review questions and its attached images and documents (a file another conversation also uses is kept) for good. It's disabled while a turn is running there.
- **Only the latest state is kept.** LangGraph saves a checkpoint after every step of every turn; once a turn finishes, the conversation's older checkpoints and the researchers' sub-run checkpoints are deleted (`prune` in `conversations.py`), and the app does the same for every idle conversation when it starts. Storage then grows with the number of messages, not with turns × steps. Stop and failure rollback still work, since a running conversation is never pruned; what's lost is stepping back to older steps, which the app never does.
- Replies stream in as they're written, with LaTeX rendered. If a reply call is retried, the text from the failed attempt is cleared instead of staying above the new one.
- **⏹ Stop** cancels a reply mid-way and puts your prompt back in the box to edit. A turn that **fails** (for example after every retry timed out) is undone the same way: the conversation is left unchanged, the error is shown, and your question is back in the box to resend.
- **One turn per conversation at a time.** The chat box is disabled while a turn runs (Streamlit's default would let a resend start a second turn alongside the first); use **⏹ Stop** to change the question. Sending in a conversation whose turn is still running in another tab is refused (the question goes back in the box): two turns started from the same saved state would overwrite each other's reply. The conversation is freed by the turn itself when it ends, or as soon as Stop rolls it back. The terminal chat (`ml_researcher.chat`) doesn't take part in this check.
- **Unanswered questions.** A turn that dies without being undone (the app restarted mid-turn, say) leaves its question with no reply. A conversation holding such questions shows a warning with **Remove unanswered questions**; a question left at the end goes back in the box.
- **Copy** under every prompt opens its raw text (markdown and LaTeX source) with a copy icon; under every reply the menu is **Copy / PDF** and also has **⬇ PDF** (see PDF export below).
- While a research turn runs, each finished researcher lists what it found (links, your files) under its step; when more than 4 sources are returned, clicking **+N more** expands the remaining sources inline (and **Show less** collapses them) directly in the browser without interrupting or rerunning the active turn.
- **🔗 Sources & Research Trace** under every saved reply persists across reloads (stored on each assistant message) with two tabs:
  - **Sources:** verified external links grouped into **Papers**, **GitHub**, **Videos**, and **Web**; **Your Notes & Code** with **👁 Preview** (inline PyMuPDF PDF page viewer + extracted page text/tables), **Open** download, and the exact passages (with section, page number or symbol/line) read during that turn; and **Attached Files** used on that turn with **👁 Preview** and **📥 Save to Notes** (copies into `<DOCS_DIR>/Imported` and indexes into ChromaDB immediately).
  - **Trace:** every step (`✓ / ⚠ / ✗`, duration in ms) and per-researcher expandable source rows.
- The sidebar shows the search queries used and the raw findings from each source, and **🔍 Check the brief's claims**: an LLM judge checks what the latest brief says about each paper, repo, video and note against the findings it was written from, and lists unsupported claims (one model call, on click).
- You can download the last reply as Markdown, or the **whole conversation as one PDF**.
- **↑ / ↓** in the chat box step through this conversation's earlier prompts (on the first / last line of the box).
- Starting or switching a conversation puts the cursor in the chat box (not on touch screens, where it would pop up the keyboard).
- The sidebar has six pages: **Researcher** (the chat), **Digest** (overnight ML paper & blog shortlist, below), **Agents** (background research & flashcard agents, below), **Nightly Lab** (sandboxed CPU A/B experiments from papers: nanoGPT, Tiny ViT or your own target, below), **Review** (spaced repetition, below) and **Dashboard** (the local log dashboard, see Monitoring).
- **☀️ Light mode / 🌙 Dark mode** in the sidebar switches the entire app (all six pages, charts, dialogs and custom source links) between Dark and Light mode in one click and remembers your choice in `~/.ml_researcher/ui_prefs.json`.
- **«** at the top of the sidebar collapses it; **»** at the top left opens it again.
- **Ask it about itself.** Residual knows its name, who developed it (`RESIDUAL_DEVELOPER`), its pages and its background agents; the agent list is read from the code, so it stays current. It tells you where to start an agent, and never claims to have started one.

### Images in questions

Attach images with **+** in the chat box (it opens **Add attachments**, which lists the allowed file types; on a phone the picker also offers the camera and gallery), by pasting a screenshot (**Ctrl+V**) or dropping files on the box, or take a photo with **📷 Camera** above it (the browser allows the camera on `localhost` or `https` only). PNG, JPEG, WebP, GIF, BMP and iPhone HEIC (via `pillow-heif`) are accepted.

- Each image is saved to `~/.ml_researcher/uploads/` (turned upright, at most 2048 px), named by its content hash, so the same image is stored once.
- The graph is text-only, so at the start of the turn the vision model (`VISION_MODEL`) writes a transcript of each image (all text, equations as LaTeX, figures described) and it is appended to your question. Router, planner, researchers, search and memory all work from it. The transcript doesn't depend on the question and is cached by image, so an image goes to the vision model once.
- On the turn the image is sent, the reply model (synthesizer or answer) also gets the **image itself**, read from disk at call time and placed outside the prompt cache; later turns use the transcript only.
- The conversation stores the image's path, not its bytes. Your question shows a thumbnail and a collapsed **What the model read from the image**.
- **Stop** or a failed turn keeps the images for the resend. Images no conversation uses (from a turn that was never resent) are deleted after a day, when the app starts.

### AI illustrations (`/imagine`)

Optional and off by default (`IMAGE_GEN=false`). When enabled with an explicit `IMAGE_MODEL` (on Vertex AI `global`; prices below), typing `/imagine <description>` in Researcher generates **one** illustration and displays it under the reply with the caption *"AI-generated illustration — may be inaccurate; not a source"*.

| `IMAGE_MODEL` | Per 1K image | 10 images (default daily cap) |
|---|---|---|
| `gemini-3-pro-image` | \$0.134 | \$1.34 |
| `gemini-3.1-flash-image` | \$0.067 | \$0.67 |

These are [Vertex AI](https://cloud.google.com/vertex-ai/generative-ai/pricing) image-output prices, checked 23 December 2026. Prompt and thinking tokens are billed on top. `IMAGE_DAILY_CAP` limits the number of images, not the spend.

- **Explicit-only, start-of-message, before the router:** detected only when the user's literal typed message starts with `/imagine <description>` inside `runner.py` before the router runs (zero router, planner, research, or attachment calls; questions like `"how does the /imagine command work?"` never trigger a paid request). If files/images are attached with `/imagine`, the reply notes that they were not sent. The router, model, tools, background agents, Nightly Lab, Nightly Digest, and evals cannot import or trigger `imagegen`.
- **Text-to-image only & follow-up safe:** sends solely the user's description (capped at `IMAGE_MAX_PROMPT_CHARS`, default 1,000) — never attachments, notes, memory, conversation history, or tool output. Follow-up turns see only the short text line and never send generated images back to the model.
- **Shared pacing, bounded retries & daily cap:** uses `llm.genai_client(timeout=IMAGE_TIMEOUT, retry_attempts=1)` (180 s timeout) so every Google HTTP request passes through the same `_pace_request` httpx hook; at most 1 retry (only on HTTP 429/503 after a 10 s cancelable wait; 504 is not retried); clicking **⏹ Stop** cancels before slot reservation, during retry backoff, or while waiting on the response; and a file-locked cross-process daily counter at `~/.ml_researcher/imagegen_usage.json` reserves a slot before the call (refunded only if the request never left the machine). Safety refusals fail cleanly without rewording or retrying, and provider errors map to static messages (never leaking raw Google error text or project details).
- **Untrusted byte validation & path safety:** requires strictly 1 inline image (`image/png`, `image/jpeg`, or `image/webp`), ≤ 15 MB, ≤ 4096×4096 px, decompression-bomb guarded via Pillow (`Image.MAX_IMAGE_PIXELS` + `load()`), and freshly re-encoded as a clean PNG (stripping metadata chunks and trailing bytes) in owner-only `~/.ml_researcher/generated/<sha256[:24]>.png`. Any caption text is capped at 300 chars, scrubbed with `guards.filter_urls(..., [])` (zero links), and escaped with `render.plain()`.
- **Cleanup, PDF export & logging:** every path read back from SQLite must pass `imagegen._in_generated()` (blocking `..`, symlinks, and outside paths) before rendering, deleting on conversation delete / `sweep_uploads`, or embedding in PDF export (remote images stay alt text under `pandoc --sandbox`). Logs `image_generated` / `image_refused` / `image_cap_reached` with model, latency, bytes, and dimensions; a refusal also logs the finish reason or the API error (type, HTTP status, shortened message), which the chat never shows (prompt text only when `LOG_PROMPTS=true`; never image bytes).

### Documents & code files in questions

The same **+** button (or drag and drop) takes **PDF** (`.pdf`), **Word** (`.docx`, legacy `.doc`), **PowerPoint** (`.pptx`, legacy `.ppt`), **LaTeX / Markdown** (`.tex`, `.md`), and **Notebooks / Code / Configs** (`.ipynb`, `.py`, `.json`, `.yaml`, `.yml`), up to 50 MB each, mixed with images in one question. **Send** next to the attachment line sends them without typing (the question becomes "Explain and summarise this attached document."). In the terminal chat: `/file <path> [question]` (or `/attach`; Linux or Windows paths, repeat `/file` for several files).

How an attached file travels through a turn:
1. **Checked and saved** (`attachments.save_any_upload`): allowed extension, not empty, not over 50 MB, and structurally readable (a real non-encrypted PDF, valid `.docx`/`.pptx`, OLE `.doc`/`.ppt`, valid `.ipynb`/`.json`, UTF-8 text). The name is cleaned (no paths, quotes or angle brackets) and the file is stored as `~/.ml_researcher/tmp_files/<content hash>.<ext>` (owner-only folder). Anything else is refused with a message naming the allowed types.
2. **Read** at the start of the turn with the shared section readers (`readers.read_sections`): `[Page N]` markers, Markdown PDF tables, PowerPoint charts and speaker notes, headings from PDF TOCs, Word styles or LaTeX `\section` commands, notebook cells with trimmed outputs, and AST-split Python files. Secrets in `.ipynb`, `.py`, `.json`, `.yaml` and `.yml` attachments are automatically redacted (`codeindex.redact`). Scanned pages, large figures and garbled-math pages (at most 4 of those per file) go to the vision model (at most 12 per upload, cached by image). Legacy `.doc` uses `antiword` (falling back to LibreOffice), `.ppt` uses LibreOffice. The full extract is cached by SHA-256 in `doc_extracts.json`. PDFs are read in a separate helper process, in the web UI, the terminal chat and background agents: a PDF that crashes, gets stuck or needs too much memory fails with a message, the app keeps running, and the memory is returned afterwards.
3. **Sized for the model (question-targeted retrieval for long files):** files up to 20,000 characters (~5k tokens) go in word for word. For longer documents, when your prompt asks about specific content, sections, theorems or page numbers, `retrieve_document_passages()` builds a `[Document outline]` and retrieves BM25 + page/section-boosted verbatim passages (with `±1` neighbor chunks) across the **entire** document at zero LLM cost. Broad summary prompts ("Explain and summarise…") fall back to multi-part condensing with quote verification. On later follow-up `answer` turns, `search_attached_files()` pulls fresh verbatim passages matching the new question from `doc_extracts.json` (even after temporary uploads are swept), but only when the question names a page or shares a distinctive word with the document (not a stopword, and found in at most half of its passages), so small talk adds nothing.
4. **Multimodal PDF page snapshots:** when you attach a PDF and name specific pages, those pages are rendered; otherwise pages with garbled math glyphs or dense diagrams are sent only if you ask about figures, tables or derivations (or the math is garbled) AND the page shares a non-trivial word with your question (most shared first). `select_pdf_page_images()` renders up to 2 targeted page PNGs and passes them directly to image-capable `MAIN_LLM`s alongside the extracted text.
5. **Added to the question** as `<attached_file name="…" type="…" coverage="…">…</attached_file>`. The router answers questions about the file directly (no search) and starts research when you ask to connect it to papers, repos, videos or your notes.
6. **Treated as data, not instructions:** commands (`/web`, `/read`, "my notes") are taken only from what you typed, so a file can't trigger them; links in a reply must come from your typed text or a verified source, never from the file; instruction-like text is logged (`prompt_injection_flag`); long-term memory gets your typed question and the file names, never the file text.
7. **Shown** in the conversation as a 📄 badge (name, characters read) with **👁 Preview** (inline PDF page viewer), **📥 Save to Notes** (copies into `<DOCS_DIR>/Imported` and indexes into ChromaDB for future conversations), and a collapsed **What the model read from the attached file**. The temporary upload is deleted when you ✕ it or when the conversation is deleted; one no conversation references is swept after a day. Documents a conversation still uses are kept (with their cached extract, capped at ~40 MB with least-recently-used eviction), so follow-up questions, Preview and Save to Notes keep working.

Log events: `step` with `node: read_file` (duration, characters), `doc_condense_failed`, `promote_to_notes`, and `files` on each `request`.

### Math check

In the web UI, tick the **Check math** checkbox above the chat box (off by default, so ordinary turns don't pay the latency) to run SymPy verification after that reply. One sandbox call re-derives the reply's key results **independently** with SymPy (at most `MATH_CHECK_MAX`, default 12, favouring the last step of each derivation and the conclusions drawn from it) and appends a **Math check** section: how many results were verified, and for each wrong one the correct formula and the step where the text slipped. The reply has already streamed by then; the status shows "Checking the math…" and the section appears when it finishes. It runs in the provider's hosted sandbox (nothing executes locally) and adds roughly 1-2 minutes. If it fails or no code ran, the reply is left as it is. In terminal chat (`ml_researcher.chat`, where there is no checkbox), `MATH_CHECK` (`auto` | `always` | `off`) still controls when it triggers. Log event: `math_check` (verified / wrong / unchecked counts).

On the posterior-mean brief of 5 December it found both errors a manual review had found (the VP velocity and the Example 2 flow-matching velocity) and verified the other key results.

### PDF export

**Copy / PDF → ⬇ PDF** under any reply, or **⬇ Whole conversation (PDF)** under the last one, makes a PDF with the equations typeset by LaTeX. Asking in the chat ("give me a pdf of this", "export this") routes to a short reply that points to these buttons instead of starting research; "pdf" in the probability-density sense is still a question. Needs (once):

```bash
sudo apt install pandoc texlive-xetex texlive-latex-extra texlive-fonts-recommended lmodern
```

The PDF is built only when clicked (about 3 s) and cached. Raw LaTeX in a reply is not executed and pandoc runs sandboxed. If a reply's math doesn't compile, the PDF is made with the math as plain text; if that fails too, you get a one-page note and the error is logged (`pdf_export_error`). `python -m ml_researcher.export` writes a self-test PDF.

### Background Agents (🤖 Agents page)

Start dedicated background agents from the **Agents** page (`app_pages/agents.py`). Each run is stored in `~/.ml_researcher/jobs.sqlite` and executed by a detached worker (`python -m ml_researcher.jobs run <job_id>`) using `ratelimit.batch_mode()` (`BATCH_RPS=1`, sharing `pacer.slot` so interactive chat stays responsive). You can switch pages or close the tab while an agent runs, **⏹ Cancel** active runs (if the worker hasn't stopped 90 s after a cancel, it is stopped for you; a run past its time limit plus 2 minutes, e.g. a hung model call, is stopped and marked failed; a recycled PID is never mistaken for a worker or signalled), and open finished outputs straight in **Researcher** (with full Sources & Trace and PDF export).

Nine background agents are built in (`ml_researcher/agents.py`):
- **📄 Paper-to-Code Deep Dive:** takes an arXiv ID, topic, or attached PDF; reads full paper sections and citation graph, pulls the top GitHub repo's `README.md` + core Python file, cross-checks your notes and code, optionally verifies key derivations with SymPy, and writes an equation-to-code study brief. If one source can't be read but another can, it goes on and says so (see below).
- **🔍 Code vs. Paper Auditor:** retrieves your implementation from the code index (or an uploaded `.py`/`.ipynb` file) and compares it line-by-line against the reference paper, your notes, and canonical GitHub code to flag ML discrepancies and produce a revision checklist.
- **🃏 Flashcard Maker:** builds 3–25 atomic LaTeX Q&A flashcards from your **Notes & Code**, an **Existing Conversation**, an **Attached File**, or an **arXiv Paper**; inserts them directly into `~/.ml_researcher/study.sqlite` with pre-populated answers (zero extra LLM calls on **Review → Flip / Show answer**) and provides a one-click **⬇ Anki (.tsv)** export with MathJax delimiters.
- **📡 Literature & Gap Radar:** scans recent arXiv papers, citing follow-ups, and allowlisted `/web` venues across 1–5 topics, diffing against your Chroma notes to highlight what's new and what's missing.
- **⚖️ Paper Comparator & Ablation Matrix:** deep-reads 2–4 papers (arXiv IDs and/or attached PDFs) and builds a side-by-side matrix of objectives, assumptions, ablations, contradictions, and SymPy-verified reductions.
- **🩺 Weak-Spot Tutor:** pulls cards you actually struggle with (a lapse, reduced ease, or last graded again/hard) from `study.sqlite` (`study.weak_cards(only_struggling=True)`), gathers fresh notes and timestamped YouTube lecture explanations, writes a targeted remedial lesson, and generates cleaner remedial flashcards.
- **🎬 Lecture-to-Notes Synthesizer:** turns a YouTube ML lecture into structured Markdown + LaTeX notes with clickable `&t=…s` timestamps, cross-linked with your local notes and optional Review flashcards. It needs the video's captions: without a transcript the job fails with the reason instead of writing notes from the title.
- **🔬 Deep Fact & Math Verifier:** decomposes a conversation brief, attached draft, or user-typed HTTPS URL (via DNS-pinned `urlreader`) into atomic claims, verifies them against arXiv, your notes, and SymPy, and outputs a claim-by-claim verdict table.
- **🧪 Minimal Repro & Sanity-Check Blueprint:** reads paper equations and GitHub reference code, runs a deterministic NumPy/SymPy toy sanity test in the hosted sandbox, and produces a clean PyTorch blueprint + unit-test checklist.

**When a paper can't be read** (arXiv is down, the PDF has no text), Paper Comparator and Paper-to-Code count only the papers they really read. If enough are left, the job goes on, and the report starts with **⚠️ Left out:** and the reason for each missing paper. If not, the job fails with `Too few papers could be read` and the same reasons.

Each agent logs which paper, repository or video it chose (with the other candidates) as a visible step; with an arXiv ID, GitHub lookups first look for repositories whose README cites that ID. Every model call, including hosted-sandbox runs and grounded `/web` searches, counts toward the agent's call budget (optional steps are skipped, not failed, when it runs out), and the gathered material is split fairly so no paper, note set or code block is cut off by an earlier long one. All agents inherit the same strict URL/SSRF/redaction guards: arbitrary URLs are refused, GitHub reads are limited to search-returned repos and secret-redacted, YouTube links are restricted to `youtube.com`/`youtu.be`, and every output report and flashcard passes through `guards.filter_urls`.

### Nightly Architecture Lab (🧪 Nightly Lab page)

Runs autonomous nightly A/B architecture experiments on local CPU (\$0) across trusted, manifest-driven targets under `ml_researcher/lab_targets/<id>/`:

- **`nanogpt_shakespeare` (default):** ~1.8M-param LLaMA-style char-level decoder-only Transformer (RMSNorm, RoPE, SwiGLU, SDPA causal attention) trained on Shakespeare (`val_loss`, lower is better, `win_threshold = 0.01`, `seeds = 3`, strict causality smoke check).
- **`tiny_vit_cifar`:** ~1.5M-param pure-PyTorch Vision Transformer (`PatchEmbed` 4×4 + CLS/pos_embed + bidirectional Pre-LN encoder + linear head) trained on a balanced 32×32 CIFAR-10 subset (`val_acc` in %, higher is better, `win_threshold = 1.5` percentage points, `seeds = 3`, `(B, 10)` output-shape + gradient smoke checks, no causality check).

Each target is defined by a `lab_target.toml` manifest (loaded via stdlib `tomllib`) with fields: `id`, `description`, `editable_files` (`["model.py"]`), `harness` (`train.py`) + `harness_sha256`, `data` + `data_sha256`, `metric` + `direction` (`lower`/`higher`), `win_threshold`, `min_t_stat` (default 2.5), `seeds`, `smoke_checks`, `param_range`, `scout_queries`, `scout_categories`, `title_reject_terms`, `shortlist_rules`, `contract`, and optional `venv`. Per-target state (seen papers, cached baselines, runs, and leaderboard experiments) is stored by `target_id` in `~/.ml_researcher/lab.sqlite`.

1. **Scout, hard pre-filter & classic backlog:** searches recent arXiv papers using the target's `scout_queries` (paced via `tools._pace`), dropping candidates in code when none of their arXiv categories are in `scout_categories` or when their title matches `title_reject_terms` (e.g. ViT/vision/JEPA/diffusion/contrastive for nanoGPT; language-only/diffusion/detection/segmentation/SSL for Tiny ViT) BEFORE calling `LAB_SHORTLIST`. Explicit `--arxiv-id` runs also pass both the hard pre-filter and shortlist check; rejected papers raise `LabRefused` and are recorded with neutral grey status `refused` (**⛔ Refused: not applicable**) plus a copyable `--force` override command on the Lab page (and CLI exit code `3` with a single clean line, no traceback; historical `'ValueError: Refused arXiv:…'` failures are idempotently migrated on startup). When a nightly run finds no new qualifying paper, it pulls **at most 1** unseen paper from `lab_targets/<id>/backlog.txt` (nanoGPT ships with 21 verified classic & recent papers including GQA, MQA, QK-Norm, ALiBi, ReZero, DeepNorm, Hyper-Connections, DenseFormer, Value Residual, nGPT, Switch, DeepSeekMoE, MLA, DyT, Gated Attention, FoX, MTA, NormFormer, Primer, and MoD; Tiny ViT ships with 12 verified ViT papers including LayerScale, ConvStem, CCT, ViT-22B, Registers, SPT+LSA, RoPE-ViT, DyT, ConViT, CvT, CoAtNet, and CAFormer).
2. **Branch & Implement:** reads the paper's architecture sections (`arxiv_read_paper`), fills `LAB_IMPLEMENT` from the target's `description` and `contract`, streams a full `model.py` edit via a 240 s-timeout coder model (`LAB_CODER_LLM`) with Lab-only transient network retries (up to 2 retries at 30 s and 90 s on `TransportError`/`httpx`/`requests`/transient `OSError` drops, sleeping in <=2 s cancel-aware slices, discarding partial streamed chunks, and counting retries against the LLM budget while failing fast on `RefreshError`/4xx/parse errors), and runs the AST sanity check + target-defined smoke test (capped at `MAX_REPAIRS = 2`, with immediate abort on no-op, duplicate code, or repeated normalized traceback).
3. **Zero-network kernel sandbox (`ml_researcher/lab_sandbox.py`):** **Linux Bubblewrap (`bwrap --unshare-all --new-session --die-with-parent --clearenv`) is the real security boundary**; the static AST check is an early sanity check / speed bump, not relied upon as a standalone barrier:
   - **Zero network access** (`--unshare-all` unshares the network namespace; connections fail with `Network is unreachable`).
   - **Zero host filesystem access** (`/home`, `/mnt`, `.env`, SSH keys, and GCP credentials do not exist inside the sandbox; `/work` is mounted read-only; verified datasets are mounted read-only at `/work/data/<file>`; only a fresh scratch `/out` dir is writable for JSON metrics).
   - **Immutable harness & pinned datasets:** both `train.py` and the dataset file are verified against their `lab_target.toml` SHA-256 hashes before every run. Datasets are never downloaded at runtime or inside the sandbox.
   - **Safe host output read:** the host opens `/out/{smoke,metrics}.json` with `O_RDONLY | O_NOFOLLOW`, verifies a regular file <= 1 MB via `fstat`, and strips all keys outside the target's expected numeric/status schema (so a malicious symlink inside `/out` can never exfiltrate host files).
   - **Disk, RAM & process caps:** `--size 256M` on `/tmp` tmpfs, `RLIMIT_AS` (3.5 GB) + `RLIMIT_FSIZE` (64 MB) applied in `train.py` before importing `model.py`, `systemd-run --user --scope -p TasksMax=64` when user systemd is available, and hard wall-clock timeouts.
   - **Minimal CPU-only venv** (`~/.ml_researcher/lab_venv`, containing only `torch+cpu` + `numpy` — no `requests`, cloud SDKs, or app packages; custom per-target `venv` environments created with `python3 -m venv` or `conda create -p` must live inside `~/.ml_researcher/`, e.g. `~/.ml_researcher/lab_venv_*`, and are never auto-installed by the app).
4. **Fair A/B training & morning report:** trains Baseline (cached per `(target, model, harness, data, steps, seeds)` fingerprint) and Variant on identical splits and seeds (`train.py` computes validation metrics directly from `logits`), judges the result (see **The verdict** below), labels every `WIN` as **WIN (needs diff review)** (branches are never auto-merged), commits each variant onto `exp/YYYYMMDD-<arxiv_id>-<slug>` via an isolated `git worktree` (`~/.ml_researcher/lab_repo` for `nanogpt_shakespeare`; `~/.ml_researcher/lab_repos/<id>` for other targets), writes local Markdown reports to `~/.ml_researcher/lab_reports/` (`YYYY-MM-DD_<target>_<run_id>.md`, `latest_<target>.md`, `latest.md`), and saves a finished conversation in **Researcher**.

**The verdict** needs a big enough difference that is also unlikely to be chance:

| Verdict | Rule |
|---|---|
| `WIN` | the mean over all seeds is better than the baseline's by at least `win_threshold`, **and** Welch's t-statistic is at least `min_t_stat` (2.5) |
| `LOSS` | the same in the other direction |
| `TIE` | everything in between |
| `FAILED` | training or a check failed, or a seed gave no result |

With fewer than 2 seeds, or no spread between them, only the threshold is used and the result is marked **unconfirmed**. The leaderboard shows t for each experiment. `lab rejudge` applies the current rule to experiments already stored, without training again.

**One-time setup (shared minimal venv + optional Tiny ViT CIFAR-10 dataset):**

```bash
# 1. Bubblewrap + minimal CPU-only PyTorch venv (shared by nanoGPT and Tiny ViT — no torchvision needed)
sudo apt install bubblewrap
python3 -m venv ~/.ml_researcher/lab_venv
~/.ml_researcher/lab_venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/.ml_researcher/lab_venv/bin/pip install numpy
python -m ml_researcher.lab init --target nanogpt_shakespeare

# 2. Optional: download official CIFAR-10 once for Tiny ViT (pinned SHA-256: 6d958be07457...)
mkdir -p ~/.ml_researcher/lab_data
curl -L -o ~/.ml_researcher/lab_data/cifar-10-python.tar.gz \
     https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
sha256sum ~/.ml_researcher/lab_data/cifar-10-python.tar.gz
python -m ml_researcher.lab init --target tiny_vit_cifar
# (If a custom target needs extra packages like torchvision, create its venv inside ~/.ml_researcher/, e.g. `python3 -m venv ~/.ml_researcher/lab_venv_custom` or `conda create -p ~/.ml_researcher/lab_venv_custom`, and set `venv = "~/.ml_researcher/lab_venv_custom"` in lab_target.toml.)

# Run manually (switch targets with --target; override applicability refusal with --force)
python -m ml_researcher.lab run --target nanogpt_shakespeare --max-papers 2 --steps 300
python -m ml_researcher.lab run --target tiny_vit_cifar --max-papers 1 --steps 200
python -m ml_researcher.lab run --target nanogpt_shakespeare --arxiv-id 2305.13245
python -m ml_researcher.lab run --target nanogpt_shakespeare --arxiv-id 2305.13245 --force

# Train the baseline ahead of time, or show the saved one (--force trains it again; `run --retrain-baseline` does so within a run)
python -m ml_researcher.lab baseline --target tiny_vit_cifar

# Recompute the verdicts of stored experiments from their saved seed values (only prints them; --apply saves)
python -m ml_researcher.lab rejudge --target nanogpt_shakespeare
python -m ml_researcher.lab rejudge --target nanogpt_shakespeare --apply

# Discover past architecture papers from a GitHub repo (auto-matches an existing target, or stages a new reviewable target if unmatched)
python -m ml_researcher.lab discover-backlog --target nanogpt_shakespeare --repo https://github.com/MAHArishbah/nanoGPT_Project --limit 8
python -m ml_researcher.lab discover-backlog --target tiny_vit_cifar --limit 8 --add
```

**Custom targets from unmatched GitHub repos:** pasting a GitHub repo whose architecture doesn't match `nanogpt_shakespeare` or `tiny_vit_cifar` (e.g. a ResNet/ConvNeXt CNN, Mamba/SSM, or Tabular MLP) into **🔍 Discover Past Papers or Import New Target from GitHub** drafts a staged target under `~/.ml_researcher/lab_staged_targets/<id>/` using our audited built-in harness templates (never LLM-generated `train.py` host I/O), an AST-checked `model.py`, and a verified `backlog.txt`. Unapproved drafts are never run overnight — you can inspect all files, run **🧪 Smoke-Test in bwrap** (mandatory before approval), set your local dataset path (inside `~/.ml_researcher/lab_data/` or `LAB_ALLOWED_DATA_DIRS`, with hidden files/folders blocked), optionally point to a custom venv/conda env inside `~/.ml_researcher/`, and click **✅ Approve & Activate Target** to pin `harness_sha256` + `data_sha256` and promote it into `~/.ml_researcher/lab_targets/<id>/`.

Schedule `scripts/nightly_lab.sh` overnight (accepts `--target <id>`, defaults to `nanogpt_shakespeare`, uses `flock`, logs to `~/.ml_researcher/logs/nightly-lab-YYYY-MM-DD.log`):

```powershell
$a = New-ScheduledTaskAction -Execute "conhost.exe" `
     -Argument "--headless wsl.exe -d Ubuntu -u <linux-user> -- bash /mnt/e/AI_ML/Prac/researchAgent/scripts/nightly_lab.sh"
$t = New-ScheduledTaskTrigger -Daily -At 2am
$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
     -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName "ML Researcher nightly lab" -Action $a -Trigger $t -Settings $s
```

### Nightly Digest (📰 Digest page)

Collects overnight ML papers and verified lab/research blog posts, ranks them locally against your interests, and leaves a morning shortlist in `~/.ml_researcher/digest.sqlite`, `~/.ml_researcher/digests/YYYY-MM-DD.md`, the **📰 Digest** page, and a finished Researcher chat thread (`digest-YYYYMMDD`) for follow-up questions.

- **Fixed sources (code-only, never editable from UI or by a model):**
  - **arXiv** (`cs.LG`, `cs.CL`, `cs.CV`, `cs.AI`, `stat.ML` from the last 36 h, up to 1,000 results in pages of 100, paced with `tools._pace`).
  - **Hugging Face Daily Papers** (`https://huggingface.co/api/daily_papers`): reads ONLY validated arXiv IDs and upvote counts, then fetches all paper metadata from the arXiv API in ONE `id_list` request.
  - **10 verified RSS/Atom feeds** (`ml_researcher/digest_sources.py`): Google DeepMind, Google Research, OpenAI News, Hugging Face Blog, PyTorch Blog, BAIR Blog, Lilian Weng, Sebastian Raschka (Ahead of AI), Andrej Karpathy, and The Gradient. Fetched sequentially at 1 req/s via `urlreader._download` (DNS-pinned HTTPS, per-hop host pinning, strict XML/JSON content types, 2 MB feed / 1 MB HF caps, 60 s deadline, `defusedxml` with DTDs/entities/externals forbidden). Links inside feed items are kept only if HTTPS, on that feed's allowed host, and free of dot segments, and are never fetched.
- **3-stage pipeline & strict budgets:**
  1. **Local BM25 pre-filter (0 model calls):** scores only newly seen items (items seen in an earlier run and blog posts older than 21 days are ignored) against `~/.ml_researcher/digest_interests.toml` (`topics`, `boost_keywords`, `exclude_keywords`, `max_items`; `0` = unlimited) plus HF upvotes, a small blog boost, recency, and penalties from items you marked *Not interested*, keeping the top 40. Items matching `guards.suspicious` are flagged, kept out of model input, and listed escaped under **⚠ Held back (suspicious text)**.
  2. **Model triage (1 structured call, no tools):** `MAIN_LLM` under `ratelimit.batch_mode()` assigns opaque IDs (`i01`..`i40`) a `0–10` relevance score, `read`/`skim`/`skip` verdict, one-sentence `why`, and up to 3 tags. Unknown IDs are dropped.
  3. **Morning write-up (1 plain-text call, no tools):** writes a short overview and 2–3 sentences per shortlisted item. Code inserts every title and link directly from SQLite and scrubs all model prose through `guards.filter_urls` (hard budget: ≤ 3 model calls, 0 embedding calls, 15 min wall-clock cap, ~22 HTTP requests/night).
- **Digest UI (`app_pages/digest.py`):** date picker for today/past digests, **🔖 Saved for later** tab, **Mark read / Save for later / Not interested** feedback buttons, **Deep dive** and **Flashcards** buttons on arXiv items (prefill the Agents page without auto-starting), **▶ Run now** detached background worker with live progress & Cancel, and `render.plain()` escaping everywhere (zero `unsafe_allow_html`, with render-time link re-validation).

**CLI & scheduling:**

```bash
python -m ml_researcher.digest estimate                 # expected HTTP/model calls (makes none)
python -m ml_researcher.digest run --dry-run            # fetch & pre-filter only (0 model calls)
python -m ml_researcher.digest run [--max-items 12]     # full run
python -m ml_researcher.digest show [--date YYYY-MM-DD] # print saved Markdown digest
```

Schedule `scripts/nightly_digest.sh` at **06:00 local time** so it finishes after the 2am Nightly Lab (`flock` on `~/.ml_researcher/nightly_digest.lock`, logs to `~/.ml_researcher/logs/nightly-digest-YYYY-MM-DD.log`, keeps 30 days):

```powershell
$a = New-ScheduledTaskAction -Execute "conhost.exe" `
     -Argument "--headless wsl.exe -d Ubuntu -u <linux-user> -- bash /mnt/e/AI_ML/Prac/researchAgent/scripts/nightly_digest.sh"
$t = New-ScheduledTaskTrigger -Daily -At 6am
$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
     -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "ML Researcher nightly digest" -Action $a -Trigger $t -Settings $s
```

### Voice input (push-to-talk, local)

Optional, off by default (`STT_ENABLED=false`). Click the microphone icon inside the Researcher chat box to record a question in the browser, transcribe it entirely on your CPU with `faster-whisper` (CTranslate2 `int8`), review/edit the transcript in the **Voice transcript** box, and press **Send**.

- **Private & local only:** audio is recorded by the browser (so you get the browser's mic permission prompt and indicator), decoded in memory with stdlib `wave` (no `ffmpeg` subprocess, no PyAV, no temp files), and transcribed locally with zero cloud STT and zero network calls. Audio bytes and transcript text are never persisted or written to logs (only metadata: model, duration, latency, char count).
- **Pinned models, no implicit downloads:** runtime loads with `local_files_only=True`. Only the explicit CLI downloads one of the two SHA-pinned Systran CTranslate2 models into `STT_MODEL_DIR/<model>` (mode `0700`) with `HF_HUB_DISABLE_TELEMETRY=1`:
  - `base.en` *(default)* — measured **1.2 s**, **370 MB RAM** on an 8.8 s spoken clip (best for interactive chat latency).
  - `small.en` — measured **6.5 s**, **765 MB RAM** on the same clip (selectable via `STT_MODEL=small.en`).
- **Repetition-loop & hallucination guard:** drops `no_speech_prob > 0.6` segments, filters silence hallucinations, and detects/collapses degenerate 2–6-word Whisper n-gram loops (raising a clean retry message if fewer than 3 words remain; logs `repetition_collapsed` metadata only, never text).
- **Human confirmation always required:** transcripts land in an editable draft box (**Send** / **Discard**); voice never auto-sends or triggers slash commands/agents on its own.
- **Memory is returned:** the model is unloaded after 5 minutes without use (`base.en` holds about 175 MB) and loaded again with the next recording.
- **Lab coexistence:** shows a small notice under the chat box when a Nightly Lab run is active (strictly read-only SQLite check — never modifies the DB or pauses/kills Lab runs).

**Setup & CLI:**

```bash
pip install faster-whisper==1.2.1
python -m ml_researcher.stt download --model base.en     # default (or small.en)
python -m ml_researcher.stt check
python -m ml_researcher.stt bench sample.wav --model base.en
```

**Environment settings (`.env`):**

| Setting | Default | Purpose |
|---|---|---|
| `STT_ENABLED` | `false` | Enable the mic button in the Researcher chat box (requires `faster-whisper` + local model) |
| `STT_MODEL` | `base.en` | Pinned model: `base.en` (1.2 s / 370 MB RAM) or `small.en` (6.5 s / 765 MB RAM) |
| `STT_THREADS` | `4` | CPU threads passed to CTranslate2 |
| `STT_MAX_SECONDS` | `120` | Maximum accepted clip duration in seconds (hard cap: 12 MB WAV) |
| `STT_MODEL_DIR` | `~/.ml_researcher/models/whisper` | Owner-only (`0700`) directory holding downloaded model folders |

### Review & Flashcards (spaced repetition)

Every study brief ends with three **Self-test** questions, and the **Flashcard Maker**, **Weak-Spot Tutor**, and **Lecture-to-Notes** agents add pre-answered **🃏 Flashcards** directly into `~/.ml_researcher/study.sqlite`. On the **Review** page:
- Filter by card type (**All** / **🃏 Flashcards** / **📝 Brief Self-test**) and by **Deck / topic** (flashcard decks appear first with due/total counts).
- **🎯 Study tab:** answer and **✓ Check my answer**, or click **Flip / Show answer** (instant for pre-answered flashcards with zero LLM calls), then grade **Again / Hard / Good / Easy** (SM-2 scheduling).
- **🃏 Browse Flashcards & Decks tab:** search all cards, inspect decks, jump straight into studying a specific deck, or export any deck to **⬇ Anki (.tsv)** with MathJax delimiters.

**Terminal:**

```bash
python -m ml_researcher.chat --thread flow-matching    # reuse a thread name to continue it
```

Commands: `/file <path> [question]` (attach a PDF, Word, PowerPoint, LaTeX, Markdown, notebook, Python or JSON/YAML file; also `/attach`), `/state`, `/graph` (prints a Mermaid diagram), `/remember <fact>`, `/quit`; add `/memory` to a message to use long-term memory.

### Your runs and commits

Ask about your own work, for example *"How did my last training run do?"*, *"Compare the val loss of my two best runs in nanogpt"*, *"What did I commit this week?"* or *"Summarise the open issues in my ml-researcher repo"*. Residual reads the answer from Weights & Biases, GitHub or the git history on this computer, without searching papers or videos. For issues, name the repository or GitHub (*"issues in my ml-researcher repo"*): *"issues in my derivation"* is researched like any other question. Put `/activity` in a message to force it. Everything else, including how-to questions about W&B or git, works as before.

| Source | What it reads | Needs in `.env` |
|---|---|---|
| Local git | commits in `CODE_DIRS`, pushed or not; without a project name, the first lines of the last 14 days' commits in all projects, with a note when a long list is shortened | nothing |
| Weights & Biases | projects, runs, settings, final metrics, metric curves; "my last run" is looked up in the project used last | `WANDB_READ_KEY` (and `WANDB_ENTITY` if your runs are in a team) |
| GitHub | your own repositories: commits, issues, pull requests, changed files | `GITHUB_READ_TOKEN` |

W&B and GitHub go through their official MCP servers and need `pip install -r requirements-mcp.txt`.

- **GitHub token:** a [fine-grained token](https://github.com/settings/personal-access-tokens/new) for only the repositories you choose, with **read-only** access to *Contents*, *Issues* and *Pull requests* (*Metadata* is added by itself). `GITHUB_TOKEN`, used for public search, is separate and stays as it is.
- **W&B key:** W&B documents no read-only keys, so the key itself could also change things. Residual only ever sends the four fixed read queries in `activity.py`; the model can't write its own. If your runs are in a team, a team service account's key limits it to that team.
- **Speed:** the lists most questions start from (projects, repositories, recent commits) are read at once before the model chooses anything else, the results go to the answer without a report in between, and a connection to W&B or GitHub stays open for 5 minutes. The first question after a pause takes a few seconds longer.
- **Guards:** only listed read tools can be called, only repositories you own are read, secret-looking values are redacted, and links are built from checked names. On public repositories, GitHub is asked to leave out text by people without write access, so their issues can be missing.
- **What leaves the computer:** what was read goes to the Gemini model that writes the answer, like your notes do.

### Use it from other AI apps (MCP)

Claude Desktop, Claude Code, Antigravity and other apps on this computer can search your notes and code. Install the extra library once: `pip install -r requirements-mcp.txt`. Then add this to the app's MCP settings (`claude_desktop_config.json` for Claude Desktop, `~/.gemini/config/mcp_config.json` for Antigravity), with your WSL user name (`whoami`) in place of `<linux-user>` and your own paths, and restart the app:

```json
{
  "mcpServers": {
    "residual": {
      "command": "wsl.exe",
      "args": ["-d", "Ubuntu", "-u", "<linux-user>", "--cd", "/mnt/e/AI_ML/Prac/researchAgent", "--",
               "/home/<linux-user>/venvs/researchAgent/bin/python", "-m", "ml_researcher.mcp_server"]
    }
  }
}
```

**Claude Code in VS Code** (a WSL window) already runs inside WSL, so it needs no `wsl.exe`. In the VS Code terminal:

```bash
cd /mnt/e/AI_ML/Prac/researchAgent
CC=$(ls -d ~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude | sort -V | tail -1)
"$CC" mcp add residual -- ~/venvs/researchAgent/bin/python -m ml_researcher.mcp_server
"$CC" mcp get residual          # should say "Connected"
```

Then start a new conversation; `/mcp` lists `residual`. It works while VS Code is open on this folder. Don't use plain `claude` here unless Claude Code is installed in WSL: it may start the Windows version (`which claude` shows a path under `/mnt/c`), which can't run this command. To remove the server: `"$CC" mcp remove residual -s local`.

To try it, ask *"Use the residual search_notes tool to find what my notes say about RoPE"*. The first search can take up to a minute, because it loads the indexes.

- **Tools:** `search_notes`, `search_code` and `find_in_code`. They only read; there is no chat, web or file-writing tool.
- **Local only:** the app starts the server and talks to it through stdin/stdout, so no port is opened. Phone and web apps can't reach it.
- **What leaves the computer:** the passages found go to the company behind the app that asked. Values that look like keys are replaced by `<redacted>`, as in the code index, with the same limits.
- **Same pace, no Cohere:** embedding calls share `LLM_RPS` with the rest of Residual. Results are not reranked, which saves the Trial key's monthly calls but can order them a little worse than in the app.
- **Memory:** the indexes load on the first search, in a worker process that ends after 10 minutes without one. Each app that uses the tools has its own worker.

### Long-term memory

The assistant remembers lasting facts about you across conversations, the way the *Generative Agents* paper (Park et al., 2023) does, and uses them only when you ask: put **`/memory`** anywhere in a message.

- **What is stored.**
  - **Memories:** short statements in a Chroma collection (`ml_memory_<model>_<dim>`, next to your notes), each with an importance from 1 to 10, when it was created and last used, its kind (`fact`, `preference`, `reflection` or `noted`) and the conversation it came from.
  - **Profile:** a few key-value facts in `~/.ml_researcher/memory.json` (learning style, current project, level, tools). You can edit the file by hand.
- **How memories are written.**
  - **Automatically:** after every finished turn, one call to the researcher model extracts at most 3 lasting facts about you, plus profile updates. It runs in the background after the reply, so it adds no wait. Set `MEMORY_AUTO=false` to turn it off.
  - **By hand:** `/remember I'm preparing for an interview in December` adds a memory (its importance is rated by one call); `/remember learning style: derivations first` sets a profile fact. Neither starts a turn.
  - A new memory nearly identical to an old one (cosine ≥ 0.92) refreshes the old one instead of adding a copy.
  - **Reflection:** once the memories written since the last reflection add up to `MEMORY_REFLECT_AT` importance (150), the model writes up to 3 higher-level insights that cite them. They're stored as `reflection` memories and recalled like any other.
- **How recall ranks memories** (only on `/memory` turns), over the `MEMORY_CANDIDATES` nearest memories:

  `score = recency + importance + relevance`, each min-max scaled to 0–1, weighted by `MEMORY_WEIGHTS` (default `1,1,1`)

  - **recency** = `MEMORY_DECAY` (0.995) ^ hours since the memory was last used;
  - **importance** = rating / 10;
  - **relevance** = cosine similarity to your message.

  The top `MEMORY_TOP_K` (8) go in, with the whole profile, as a `WHAT I REMEMBER ABOUT YOU` block: in the findings on research turns, in the system prompt on answer turns. The block is marked as data and is only for fitting the answer to you, never a source. Recalled memories count as used, so what keeps helping stays fresh. Recall costs one embedding call; the sidebar's **Memories used in the last turn** shows what went in.
- **Your control.**
  - The sidebar's **🧠 Memory** panel lists every profile fact and memory, each with ✕ to delete.
  - Deleting a conversation also deletes the memories learned from it.
  - Everything stays in the owner-only data folder.
  - Logs: `memory_write`, `memory_recall`, `memory_reflect`, `memory_error`.

### Changing prompts

All model instructions live in [`ml_researcher/prompts.md`](ml_researcher/prompts.md): the router, planner, researchers, reviewer, study brief, answers, summaries, `/read` and `/web`, image captions and the evaluation prompts. Each starts at a `=== NAME ===` line, with a note on which step uses it and which `{placeholders}` the code fills in. Edit the text and restart the app. Tool descriptions are the one exception: they stay as docstrings in `tools.py`, where LangChain reads each tool's argument descriptions.

The planner, reviewer and brief writer see your full message, not just the router's short topic, and the brief has a **Your questions** section that answers every part of your request under its own heading. Each point under **What my notes cover** ends with the file(s) it came from, e.g. `(GLM_reference_notes.pdf)`.

## Monitoring

Every turn writes JSON log lines to `~/.ml_researcher/logs/agent.jsonl`:
- one `step` event per graph node
- one `tool_call` event per tool call: tool, status (ok, empty, error, duplicate, budget), hits, duration and the query sent, tagged with the turn's `request_id`
- one `request` event per turn, with status, error code, route, turn number, main and researcher model, latency, time to first token (TTFT), time per output token (TPOT) and token counts
- one `notes_search` or `index_search` (code) event per index search, with the time spent on Google sign-in, embedding the query, loading the index, keyword search and reranking

Every other line written during a turn (cache, guards, rerank, SDK retries, ...) carries the same `request_id` and `thread_id` (the conversation), so `grep '"request_id": "<id>"'` shows a whole turn. Indexing also writes an `ingest_file` event per file. To summarize the local log:

```bash
python -m ml_researcher.log_report --last 200    # p50 / p95 per metric and per step
grep '"event": "tool_call"' ~/.ml_researcher/logs/agent.jsonl | grep search_my_code | tail   # one tool's calls
grep '"request_id": "<id>"' ~/.ml_researcher/logs/agent.jsonl                                # everything in one turn
grep '"event": "request"' ~/.ml_researcher/logs/agent.jsonl | tail -1 | grep -o '"request_id": "[^"]*"'   # id of the last finished turn
grep '"thread_id": "RAG"' ~/.ml_researcher/logs/agent.jsonl                                  # one conversation
grep '"event": "notes_search"' ~/.ml_researcher/logs/agent.jsonl | tail -3                   # why was a search slow?
```

Fields are written as `"key": "value"`, with a space after the colon; a pattern without the space matches nothing. Each turn has its own `request_id`, so a follow-up never shares one with the turn before it.

Warnings worth grepping for (`"event": "..."`): `researcher_error` (a researcher failed; the error text is logged with secrets and sign-in tokens removed), `router_fallback`, `review_skipped`, `history_summary_failed`, `model_backoff`, `cache_error`, `rerank_error`, `url_read_failed`, `article_condense_failed`, `injection_suspect`, `url_removed` (a link no tool returned was stripped from a reply) and `code_redacted`. SDK retries have no event field: `grep Retrying`.

**Local dashboard.** The **Dashboard** page in the web UI's sidebar reads the same log and refreshes every 30 s. It doesn't repeat the Cloud dashboard's p50/p95 trends; it breaks them down instead:

| Panel | Shows |
|---|---|
| 1. Speed by model | p50 / p95 time to first word and latency, failure rate and cache hits per main model; each turn as a dot (time to first word against input tokens) |
| 2. Where the time goes | the last 15 turns as bars split into wall-clock phases: route, plan, research (parallel), review, write, unfinished / waiting |
| 3. Reliability | retried model calls per hour by cause (ReadTimeout, ConnectError, 429), which never reach Cloud Logging; failed and stopped turns with the step that failed |
| 4. Context growth | input tokens turn by turn for the 8 most recently active conversations |
| 5. Tool mix | calls per turn for each tool (research tools per research turn, W&B, GitHub activity and git tools per turn about your own runs and commits), and the share of turns that use it; per tool, the share of calls that came back empty, failed or weren't run, mean hits, and p50 / p95 time of the tool alone |
| 6. One turn's timeline | a chosen turn's steps on a time axis, with retried calls marked and any time stuck in an unfinished call; below it, every tool call in the turn with its query, status, hits and time |

Filters in the sidebar: time range, route and main model. Turns logged before the model field existed show as "not logged". Times are in `DASHBOARD_TZ` (default UTC; e.g. `Asia/Kolkata`).

With `LOG_TO_GCP=true`, the same events go to Cloud Logging. To create the log-based metrics and the **"ML Researcher Agent"** dashboard (requests, errors, p50/p95 latency, TTFT, TPOT, step latency, input and output tokens per turn, tool calls per research turn), run this once:

```bash
python scripts/setup_gcp_metrics.py
```

It's safe to re-run: metrics are updated and the dashboard is replaced.

## Evaluation

`ml_researcher/evaluate.py` measures how well the notes search finds the right passages, and how good answers built from those passages are. The golden set (`evals/golden.jsonl`) and every run's results (`evals/runs/<time>-<kind>/summary.json` and `per_query.jsonl`) are saved in the project folder. Generation metrics need DeepEval: `pip install -r requirements-dev.txt`.

```bash
python -m ml_researcher.evaluate build --root /mnt/e/AI_ML/ML --n 100   # golden set, run once (about 10 min)
python -m ml_researcher.evaluate retrieval                               # about 1 s per question per mode
bash scripts/run_eval.sh 30          # generation eval as a detached batch job: 30 questions, resumable
```

**Golden set** (`evals/golden.jsonl`): Gemini writes questions with reference answers from random chunks of random indexed files. It skips tables of contents, reference lists and fragments. The default mix is 75% single-hop and 25% multi-hop:
- **Single-hop:** the question is written from one chunk.
- **Multi-hop:** the question needs one chunk plus its closest chunk from a *different* document. Pairs that are near-copies are skipped.

The set is reproducible with `--seed`, and it won't overwrite an existing set unless you pass `--force`. Read through a sample before trusting it: generated questions sometimes come out too easy or too vague.

**Retrieval:** three modes are run side by side: `rerank` (hybrid + Cohere), `hybrid` and `vector`. Use `--modes` to pick a subset. The `rerank` mode is skipped if no Cohere key is set. Results are reported for all questions, single-hop and multi-hop, at two levels:
- *Chunk level:* the exact gold passage, or an identical copy of it, must be retrieved.
- *File level:* any chunk from the right file counts.

| Metric | Meaning |
|---|---|
| `recall@k` | share of gold passages found in the top k (for multi-hop, the share of hops found) |
| `precision@k` | share of the top k that is relevant |
| `hit@k` | at least one gold passage in the top k |
| `mrr` | 1 / rank of the first relevant result |
| `dcg@k`, `ndcg@k` | rank-discounted gain, and gain divided by the ideal |
| `all@k` | multi-hop: *every* hop is in the top k |
| `mrr_all` | multi-hop: 1 / the rank at which the last hop appears |

**Generation:** answers are produced from the top 5 full passages (the same text the agent's notes tool sees, shortened to its 12,000-character limit the same way) and judged by DeepEval, with Gemini as the judge:
- **faithfulness:** whether the claims in the answer are supported by the retrieved passages.
- **answer relevancy:** whether the answer addresses the question.
- **answer correctness:** a G-Eval comparison against the reference answer.

Reasons for every score are saved in `per_query.jsonl`, so you can see why a question failed. For example, an answer can be fully faithful but still wrong, because retrieval missed the passage and the model correctly said the notes don't cover it.

Run evaluations after an ingest has finished. While an ingest is running, searches keep rebuilding the keyword index (about 5 s for 44k chunks), so runs are slow, and the index keeps changing under the evaluation.

**Request budget.** Every eval command runs in batch mode: model and embedding calls at `BATCH_RPS` (1/s), plus the shared limit across processes. Each command prints how many requests it will make before it starts. Rough costs:

| Command | Google requests | Cohere |
|---|---|---|
| `retrieval` (per mode, 100 questions) | 100 query embeddings (cached across modes in one run); `multi` modes add 100 rewrite calls + 200 embeddings | 100 per rerank mode, run one at a time |
| `generation --limit 30` | about 8 per question (answer + DeepEval judge calls) | 30 |
| `router` | 1 per item (35) | none |
| `audit` | 1 per brief | none |
| `pilot` | 1 summary per file + 1 embedding per chunk (about 6,200; `--dry-run` prints it) | none |
| `realistic build` | per query: 1 query embedding + 1 judge call (74 queries: about 15 min) | 1 per query |
| `realistic eval` | 1 query embedding per query (cached across modes) | 1 per query per rerank mode |
| `code_eval eval` | 1 query embedding per query (cached across modes; 90 queries) | 1 per query in the rerank mode (about 10 min at 9/min) |

**Retrieval upgrades** (multi-query and context headers are off by default, wider passages are on; turn one on only once an eval shows it helps):
- **Multi-query** (`MULTI_QUERY=2`): each notes search is reworded twice by the fast model (synonyms, acronyms spelled out, textbook terms); all wordings are searched and fused, then reranked against the original. Eval modes `multi` and `multi-rerank`.
- **Wider passages** (`NEIGHBOR_HITS=2`, the default since 6 December 2026; `0` turns it off): search still matches small chunks, but the best 2 hits come back with the chunk before and after them, merged without the overlap. Local reads only, no extra requests. It doesn't change what is found, so it is measured with `generation` (whose `--neighbors` defaults to `NEIGHBOR_HITS`; `--neighbors 0` compares without it).
- **Context headers** (`CONTEXT_HEADERS=true`): every chunk is embedded with a 1-2 sentence summary of its document (one model call per document, cached in `doc_context.json`). It uses its own collection (`ml_notes_ctx_…`), so turning it on means a full re-index (the next ingest fills it: about 44k embedding requests, ~12 h at 1/s) and turning it off goes straight back. To measure it first without that cost, `evaluate pilot` builds two small indexes over the same 120 files the golden questions come from: `pilot_base` (vectors copied from the main index, free) and `pilot_ctx` (re-embedded with headers); then compare `retrieval --index pilot_base` with `retrieval --index pilot_ctx`. `pilot` is resumable.

**Realistic eval** (`ml_researcher/realistic.py`): the golden questions are written from single chunks, so they reuse that chunk's words and favour the current chunking. This set uses real requests instead: your own questions from saved conversations, word for word (typos, several questions in one, "refer my notes"), plus notes searches the researchers actually sent (from the logs).

```bash
python -m ml_researcher.realistic build --dry-run     # request estimate
python -m ml_researcher.realistic build               # pool + judge -> evals/realistic.jsonl (resumable)
python -m ml_researcher.realistic review              # evals/realistic_review.md, to check labels by eye
python -m ml_researcher.realistic eval [--modes vector,hybrid,rerank] [--index main|pilot_chunk] [--neighbors 2]
```

- **Labels by pooling:** for each query, the top 10 of vector, keyword, hybrid and reranked search are merged, and the judge (`JUDGE_MODEL`, prompt `REALISTIC_JUDGE`) grades each passage (2 = answers the request or one part of it, 1 = supporting) and copies its most relevant sentence verbatim. Quotes that aren't verbatim are dropped.
- **Labels are quotes, not chunk ids:** a retrieved passage counts as finding a label when it contains the quote (at least 80% of its word 3-grams), so the same set scores any chunking, embedding or context-header change.
- **Metrics:** `hit@k` and `mrr` on the grade-2 labels, `recall@k` over all labels (each counted once), graded `ndcg@10`; reported for all queries, your own wording (`user`) and researcher queries (`tool`). Without a Cohere key the rerank modes are left out, and searches where reranking failed are counted in the results.
- **Review:** pooling only sees what today's retrievers find. The labels in this repo's run were reviewed by independent agents (each label re-read, the notes searched for missed passages, every change checked by a second agent before it was applied, every added quote checked mechanically); the judge's original labels are kept in `evals/realistic.judge.jsonl`. Fix a label by setting its `grade` to 0 in `evals/realistic.jsonl`.
- The query and label files contain your own chat messages, so they are kept out of git (`.gitignore`); only the code and the run summaries are committed.

**Code search eval** (`ml_researcher/code_eval.py`): does code search find the right function in your own projects?

```bash
python -m ml_researcher.code_eval build               # evals/code_exact.jsonl, from the AST (no model calls)
python -m ml_researcher.code_eval check               # do the hand-written labels still exist in the index?
python -m ml_researcher.code_eval eval [--modes rerank,hybrid,live]
```

- **Modes:** `rerank`, `hybrid` and `vector` score `search_my_code`; `live` scores `find_in_my_code` on the two exact query types (no model calls).
- **Three query types, reported separately:** "where is X defined" and "where is X called" are generated from your Python files; intent queries ("where do I apply rotary embeddings") are written by hand in `evals/code_intent.jsonl`, with the `path :: symbol` answers that count as right.
- **Labels are path + symbol**, not chunk ids, so re-indexing doesn't break the set. Only files whose indexed version matches the one on disk are used, so the score measures ranking, not how fresh the index is.
- **Metrics:** `hit@1`, `hit@5` and `mrr`, plus `recall@5` / `@10` / `@30` for call sites, where every caller should be found.
- The queries name your private projects, so the query files and each run's `per_query.jsonl` are kept out of git; only `summary.json` can be committed.

**Router regression set** (`evals/router.jsonl`): 35 labelled messages, with and without a brief in the conversation, covering research, answer and export, plus traps such as "derive the pdf of a Gaussian". `python -m ml_researcher.evaluate router --min-accuracy 0.95` exits with an error below 95%, so it can guard prompt edits.

**Brief audit:** `python -m ml_researcher.evaluate audit [--thread NAME]` checks every saved conversation's latest brief (the only one whose findings are kept) the same way as the sidebar button, and reports the share of supported source claims.

**Tests:** `python -m pytest` (676 tests; about 2 minutes with `-n 6`, which runs six at a time) runs the unit, security and Streamlit `AppTest` UI integration tests in `tests/`: single-user authentication (`tests/test_auth.py`: scrypt hashing/bounds, loopback vs non-loopback fail-closed policy in `start.py` and `ui.py`, brute-force lockout without password logging, Sign in/Sign out `AppTest`, and hash-rotation session invalidation), security audit regression tests (`tests/test_security_audit_fixes.py`: PDF math-mode LaTeX & image-staging hardening, upload/attachment/agent path confinement & vision bomb guards, subprocess `.env` secret stripping & IPC bounds, OOXML ZIP bomb guard, chunk-spanning PEM/connection-string redaction, IPv6/`www.`/non-HTTP/`read_url`-prefix URL guards, redirect allow-list pinning, `activity_researcher` follow-up allowlists, memory poisoning guards, and Nightly Lab AST/hard-rlimit checks), AI illustrations (`tests/test_imagegen.py`: off-by-default & empty-model zero-call checks, start-of-message explicit-only `/imagine` parsing & package-wide AST import boundary, text-to-image-only with attachment notice & no follow-up image resend, dedicated `IMAGE_TIMEOUT` & non-retryable 504, static sanitized errors without raw provider details, Stop-button cancellation before slot/during retry/in-flight, shared `_pace_request` hook + ≤1 retry on 429/503 + cross-process file-locked daily cap race, untrusted PNG/JPEG/WEBP validation + bomb/dimension/size/metadata/trailing-junk tests, `_in_generated` path safety across UI/delete/sweep/PDF export, link-free escaped captions, no-code-exec/no-HTTP AST test, and `LOG_PROMPTS` + `request_id`/`thread_id` correlated logging), Nightly Digest (`tests/test_digest.py`: fixed-source & off-host redirect refusal, SSRF private/loopback/link-local blocks, no-code-execution AST check & launcher validation, HTML/PDF content-type rejection, `defusedxml` billion-laughs/XXE/DTD rejection & 2 MB/1 MB size caps, unsafe item-link dropping, no-tools model triage/write-up ID validation & URL scrubbing, prompt-injection quarantine, hard model/embedding budgets, `/read` default regression, BM25 pre-filter, TOML validation, `estimate`/`--dry-run` CLI, `render.plain()`, stale-run reaper/cancel, Agents prefill without auto-start, and Digest UI `AppTest`), assistant identity (`tests/test_about.py`: Residual name, developer and agent list read from the code), Residual branding & SVG asset safety (`tests/test_branding.py`: light/dark/icon SVG safety, browser tab titles, and `AppTest` rendering of `ui.py` and five of its pages; the sixth, Digest, has its own `AppTest`), local push-to-talk speech-to-text (`tests/test_stt.py`: untrusted WAV validation/downmix/resampling, fake-model transcription, silence-hallucination & repetition-loop guards, non-blocking lock, SHA-pinned download CLI, zero-content privacy logging, read-only Lab-active notice, missing-package fallback, and Researcher UI voice-draft review/discard without auto-send), Nightly Architecture Lab (target TOML manifest validation, harness & dataset SHA-256 verification, venv & dataset path allow-list guards blocking `/`, `$HOME`, `/usr`, non-venvs and hidden files/folders, symlink-exfiltration & `O_NOFOLLOW` regression probe, output schema sanitization, `bwrap` kernel isolation, `--size` tmpfs & `TasksMax` limits, nanoGPT causality-leak detection & Tiny ViT shape/grad smoke contract, hard applicability pre-filter, explicit-ID `LabRefused` grey status / CLI exit 3 / idempotent migration & `--force`, Lab-only transient network retries with cancel-aware waits and fresh-stream restarts, classic-paper backlog fallback, GitHub repo matcher & staged custom-target approval gates for mandatory smoke test, harness template integrity and overwrite confirmation, SQLite per-target migration, multi-seed statistical Welch t-stat WIN rule & `rejudge`, AST sanity check, anti-repetition loop breakers, budget caps, git worktree branch isolation, baseline caching, morning reports and Lab UI target picker), document & code attachments (PDF/Word/PowerPoint/LaTeX/Markdown/Jupyter/Python/JSON/YAML validation, secret redaction, question-targeted retrieval on long PDFs and follow-ups, stratified long-document summaries, multimodal PDF page snapshots, condensing, router/runner integration, cleanup, export, and Save-to-Notes promotion), PDF `[Page N]` tags and Markdown tables, `/read` arXiv HTML/PDF full-text with LaTeX preservation, extended researcher tools (`arxiv_read_paper`, `arxiv_citations`, `github_code_search`, `github_read_file`, `youtube_transcript`, `/web` venue reading) with strict URL/SSRF/allow-list guards, interactive `+N more` sources, persistent **Sources & Research Trace** UI and inline PDF page preview, the realistic eval's quote matching and scoring, rendering, link guards, retrieval helpers, image saving and cleanup, PDF export, study scheduling, conversation search, section breadcrumbs, whole-equation chunking, batched embeddings, keyword-index caching, prompt-cache failures, eval resume, incremental log loading, and atomic JSON writes.

The speed and reliability work of December 2026 has its own tests: starting with `start.py`, also over HTTPS (`test_start.py`), what is loaded when (`test_fast_start.py`, `test_first_load.py`, `test_light_imports.py`, `test_module_check.py`, `test_warm_up.py`), memory (`test_page_memory.py`, `test_pdf_memory.py`, `test_stt_idle.py`), stuck, crashing and memory-hungry PDFs (`test_pdfworker.py`), the saved keyword index and its checksums (`test_bm25.py`), reading Chroma's file from a separate process (`test_chroma_peek.py`), which files an ingest picks (`test_ingest_plan.py`, `test_notes_walk.py`), Google sign-in (`test_google_auth.py`), Cohere's monthly limit (`test_rerank_quota.py`), and redacted errors and search timings in the log (`test_better_logs.py`).

Tests never touch the internet: a fixture makes every socket connection fail (a few start their own server on `127.0.0.1` in a separate process), and model calls are replaced by fakes. Models and the Google client are created on first use, so the tests (and non-Google setups) import without `GOOGLE_CLOUD_PROJECT`.

**Eval robustness:** the golden-set writer, the answerer and the DeepEval judge back off on 429s like the app does, and a judge that is out of quota fails the metric instead of sending a second request. `generation --resume <run folder>` keeps finished questions and re-measures only the metrics that failed, reusing the saved answer.

### Results (29 October 2026)

Retrieval on the 100-question golden set (75 single-hop, 25 multi-hop), with 42,527 chunks in the index (the questions were sampled when it held 39,154). Chunk level: the exact gold passage must be retrieved.

| Metric | **Rerank** (hybrid + Cohere, 15 → 5) | Hybrid (vector + BM25) | Vector only |
|---|---|---|---|
| hit@1 | **0.44** | 0.40 | 0.35 |
| hit@3 | **0.67** | 0.59 | 0.61 |
| hit@5 (what the agent sees) | **0.82** | 0.67 | 0.68 |
| hit@10 | **0.85** | 0.82 | 0.80 |
| MRR | **0.58** | 0.52 | 0.49 |
| nDCG@5 | **0.60** | 0.50 | 0.50 |
| recall@5 | **0.76** | 0.62 | 0.64 |
| Multi-hop: both hops in top 5 / top 10 | 0.44 / **0.80** | 0.40 / **0.80** | **0.48** / 0.76 |
| File level: hit@5 / MRR | **0.85 / 0.65** | 0.78 / 0.62 | 0.77 / 0.58 |

- **Reranking adds 15 points to hit@5,** well beyond the noise for 100 questions (about ±9 points).
- **Multi-hop is the weak spot:** both pieces of evidence reach the top 5 less than half the time. The reviewer's follow-up searches are meant to cover this.
- **A rerank call takes about 0.5 s on its own.** The eval measured 5.5 s per query because Cohere throttled the parallel workers.

**Generation** (30 October 2026, the first 30 golden questions: 24 single-hop and 6 multi-hop). Answers come from the top 5 reranked full chunks, with `gemini-3.8-flash` as both answerer and DeepEval judge, paced at 1 call per second. Run: `evals/runs/20261030-153656-generation/`.

| Metric | All | Single-hop | Multi-hop | Pass rate at 0.5 |
|---|---|---|---|---|
| Faithfulness | **0.99** | 1.00 | 0.96 | 100% |
| Answer relevancy | **1.00** | 1.00 | 1.00 | 100% |
| Answer correctness | **0.95** | 0.95 | 0.97 | 100% |

- **22 of 30 answers are fully correct.** The lowest scores (0.7) are an answer that added an incorrect variant of the Bellman target, and one that missed some of the reference's key points.
- **Only one answer has an unsupported claim:** a multi-hop question, with faithfulness 0.75.
- **No answer fell back to "the notes don't cover this".** Even when the exact gold chunk missed the top 5, neighbouring or duplicate chunks carried enough of the answer.

**Read these as an upper bound:**
- **The same model wrote the golden questions, answered them and judged them,** which tends to inflate scores (self-preference).
- **Scores near 1.0 leave little room to show improvements.**
- **30 questions give wide error bars,** and only 6 of them are multi-hop.

A judge from another provider (`JUDGE_MODEL=anthropic:…`) and harder, human-checked questions would give a more trustworthy number.

### Results (4 December 2026): retrieval upgrades

None of the three upgrades helped on the golden set, so all stay off.

**Multi-query** (main index, 44,022 chunks, 100 questions, chunk level):

| Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| hybrid | 0.40 | 0.60 | 0.67 | 0.81 | 0.522 |
| hybrid + multi-query | 0.30 | 0.53 | 0.63 | 0.73 | 0.433 |
| rerank (current) | **0.44** | **0.69** | **0.83** | **0.84** | **0.583** |
| rerank + multi-query | 0.43 | 0.66 | 0.79 | 0.80 | 0.562 |

Each rewording adds a vector and a keyword ranking to the fusion, so rewordings outvote the original and pull in related-but-wrong passages. The golden questions are written from the passages, so their wording already matches the notes; multi-query might still help questions phrased very differently from your notes, which this set doesn't test.

**Context headers** (pilot indexes over the same 120 files, 97 questions: three files chunk differently now than when the main index was built, so their questions were left out):

| Index | Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|
| plain chunks | hybrid | **0.495** | **0.804** | **0.897** | **0.959** | **0.659** |
| with document summary | hybrid | 0.474 | 0.753 | 0.887 | 0.928 | 0.627 |
| plain chunks | rerank | **0.691** | **0.918** | **0.959** | **0.969** | **0.806** |
| with document summary | rerank | 0.670 | 0.897 | 0.928 | 0.938 | 0.783 |

Slightly worse everywhere: one summary shared by every chunk of a document pulls that document's chunks toward each other, which makes the right chunk harder to tell from its neighbours. (Scores are higher than on the main index because the pilot holds 6,089 chunks, not 44,022.) No full re-index was done.

**Wider passages** (generation, 30 questions): faithfulness 0.988 → 1.000, relevancy 0.984 → 0.978, correctness 0.972 → 0.969 with the best 2 hits widened, for about 50% more text per answer. Both runs are at the ceiling of this set, so no gain can be shown. It was later turned on by default (6 December 2026): it costs no requests and showed no harm.

**Router:** 100% (35/35). **Brief audit** ("fisher curvature"): 10/10 source claims supported.

### Results (6 December 2026): after the robustness changes

Re-run after the changes listed under [Changes on 6 December 2026](#changes-on-6-december-2026), on the same index (old chunking), to check nothing regressed.

- **Router:** 100% (35/35).
- **Retrieval** (main index, 44,061 chunks, 100 questions, chunk level): rerank hit@1 0.44, hit@5 0.83, MRR 0.583; hybrid hit@1 0.40, MRR 0.522; vector hit@1 0.35, MRR 0.490. Identical to 4 December.
- **Generation** (30 questions, wider passages on): faithfulness 0.967, relevancy 0.993, correctness 0.967; every metric passes at 0.5 on every question. Within noise of 4 December (1.000 / 0.978 / 0.969). The two faithfulness 0.5 scores are an answer that called an accuracy drop an AUC drop, and a correct answer with one claim the passages don't state.

Run folders: `evals/runs/20261206-135440-router/`, `…-135519-retrieval/`, `…-140945-generation/`.

### Results (6 December 2026): section-aware chunking pilot

The 10 golden-set files the new chunking changes most were rebuilt in a copy of the main index (603 embedding requests) and compared on the 10 questions that touch them, matching gold passages by text: rerank hit@5 0.75 → 0.65, hit@10 0.95 → 0.80, hybrid slightly lower as well. Too few questions to separate from noise, and the golden questions were written from the old chunks, so this test favours them. No full re-index was done; new and changed files get the new chunking through the normal ingest. Run: `evals/runs/20261206-151832-chunk-pilot/`.

### Results (6 December 2026): realistic eval

73 labelled queries (56 in your own wording, 17 researcher queries; one has no answer in the notes), 813 labels after review (606 grade 2), main index:

| Mode | hit@1 | hit@5 | recall@5 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| vector | 0.644 | 0.863 | 0.295 | 0.485 | 0.750 | 0.681 |
| hybrid | 0.589 | 0.863 | 0.339 | 0.467 | 0.716 | 0.671 |
| **rerank** | **0.836** | **0.932** | **0.374** | **0.532** | **0.874** | **0.780** |

- **The reranker matters most on real questions:** a directly relevant passage comes first for 84% of queries, against 59–64% without it.
- **Keyword search depends on the wording:** on your own wording hybrid is *worse* than vector alone at rank 1 (0.55 vs 0.64: typos such as "emperical" or "detla" don't match the notes), while on the researchers' queries it is better (0.71 vs 0.65). The notes tool only ever receives researcher queries, so hybrid stays on.
- **Recall@k looks low because queries have many relevant passages** (about 11 each, often copies of the same notes in several files); `hit@k` and `nDCG` are the numbers to compare.
- Not comparable with the golden set, where only one exact chunk counts.

Run: `evals/runs/20261206-163801-realistic/`.

### Results (22 December 2026): code search

90 queries over the author's own projects: 40 "where is X defined", 30 "where is X called", 20 intent queries.

| Mode | defined: hit@1 / hit@5 / MRR | called: hit@5 / recall@5 / recall@10 | intent: hit@1 / hit@5 / MRR |
|---|---|---|---|
| `live` (`find_in_my_code`) | 0.75 / **0.975** / **0.852** | **0.533** / **0.483** / **0.663** | not measured (exact names only) |
| `hybrid` | 0.75 / 0.85 / 0.801 | 0.467 / 0.313 / 0.415 | 0.50 / 0.80 / 0.640 |
| `vector` | **0.775** / 0.90 / 0.832 | 0.267 / 0.148 / 0.204 | **0.65** / **0.95** / **0.797** |

- **Exact search finds more of the callers:** 66% of all call sites are in its first 10 matches, against 42% for the index, and 93% are in its first 30 (the index was only asked for 10). That is why the code researcher has both tools.
- **Its first match is the definition,** by design, so its hit@1 for "where is X called" is 0.
- **For questions by meaning, vector search alone did better than hybrid** (20 queries, so a rough guide). The reranked mode the app uses with a Cohere key has not been measured yet.

Runs: `evals/runs/20261222-182602-code/` (live), `evals/runs/20261222-183909-code/` (hybrid, vector).

### Changes on 25 December 2026

- **Ask about your own runs and commits:** W&B, GitHub and local git, read-only ([setup](#your-runs-and-commits)).
- **Other AI apps can search your notes and code** through a local, read-only MCP server ([how to connect one](#use-it-from-other-ai-apps-mcp)).
- **Faster answers about your runs and commits:** lookups take 0.1–2 s instead of 1.6–5 s once connected, and there are fewer of them.
- **"Stop" goes away sooner:** creating a context cache for one conversation no longer holds up the others.
- **One pace for Cohere, arXiv, YouTube, Semantic Scholar, OpenAlex and the digest feeds across all processes.** Until now each process kept its own, so the app and a background agent together could go over a limit. The pacing of model and embedding calls is unchanged.

### Changes on 24 December 2026

Mostly speed, memory and reliability. Prompts, models, how search results are ranked, and the pacing of Gemini, embedding and Cohere calls are unchanged. Timings are under [Performance](#performance).

- **Faster start:** `python start.py` loads the libraries while the browser opens the page. Heavy libraries load on first use, large parts that are never used are skipped (`lazy.py`, `light_imports.py`), and the rest warms up in the background.
- **Faster clicks:** Streamlit's check for edited files remembers what it has already looked up (`module_check.py`), and Python's garbage collector no longer goes through all loaded libraries after every click.
- **Faster search, less memory:** the keyword index is much smaller, is saved next to the database and is checked against SHA-256 checksums before use (`bm25.py`). Chunk counts and file lists are read without loading the vector index, by a small separate process (`chroma_peek.py`), which also removed a possible freeze between database reads and writes.
- **PDFs are read in helper processes** (`pdfworker.py`) in the web UI, terminal chat, background agents and ingest. A PDF that crashes, gets stuck for 180 s on a page or needs over `PDF_MEMORY_MB` fails alone. Not on native Windows; the Nightly Lab and the evaluation scripts still read PDFs in their own process.
- **Ingest:** notes folders are listed in parallel, and unchanged files are no longer embedded again because of rounding in their stored modification times.
- **Google sign-in** is shared by all model and embedding clients, waits at most 10 s per try (3 tries), and starts right after launch.
- **Cohere's monthly limit:** once it is used up, searches keep the fused order for 15 minutes before asking again, instead of retrying every time.
- **Paper Comparator and Paper-to-Code** count only the papers they really read, and name the ones left out.
- **Exact code search** lists the folders again when it finds nothing or a listed file is gone.
- **Voice:** the model is unloaded after 5 minutes without use.
- **Logs:** errors of a failed researcher (`researcher_error`, with secrets and sign-in tokens removed) and the time each part of a search took (`notes_search`, `index_search`).

### Changes on 22–23 December 2026

- **Nightly Digest (`📰 Digest` page):** a morning shortlist from arXiv, Hugging Face Daily Papers and 10 blogs (see [Nightly Digest](#nightly-digest--digest-page)).
- **AI illustrations:** `/imagine <description>`, off by default, with a daily cap (see [AI illustrations](#ai-illustrations-imagine)).
- **Check math** is now a checkbox in the web UI, off by default, instead of running by itself after replies with derivations.
- **Live code search:** the code researcher can look up exact names in the files as they are now (`find_in_my_code`), and [code search has its own eval](#results-22-december-2026-code-search).
- **A second research turn builds on the previous brief:** planner, reviewer and brief writer get its headings and links.
- **Fewer things get lost:** Python checks always see the latest follow-up findings; long search results are shortened hit by hit instead of being cut in the middle; if summarising a long conversation fails, the turn still answers.
- **A running app notices when an ingest has finished** and refreshes its keyword index.

### Changes on 17–18 December 2026

- **The app is now called Residual,** with a logo, tab titles per page, and answers about itself. The Python package (`ml_researcher`) and the data folder keep their names.
- **Voice input:** push-to-talk, transcribed on your own CPU (see [Voice input](#voice-input-push-to-talk-local)).
- **Nightly Lab:**
  - WIN and LOSS now need a statistical test as well as the threshold, with 3 seeds per variant for both built-in targets; `lab rejudge` applies the rule to older results.
  - A GitHub repo can suggest past papers for a target's backlog, or become a new target of your own after a smoke test and your approval.
  - Papers that don't fit a target get the status `refused` instead of looking like a failure, and short network errors are retried.
- **Long PDFs:** summaries of long attached documents cover all of their parts.

### Changes on 16 December 2026

- **Nightly Architecture Lab (`🧪 Nightly Lab` page, `ml_researcher/lab.py`, `ml_researcher/lab_sandbox.py`, `ml_researcher/lab_targets/`, `scripts/nightly_lab.sh`):** autonomous local-CPU (\$0) multi-target nightly A/B paper experimentation pipeline (`nanogpt_shakespeare` + `tiny_vit_cifar` manifests loaded via stdlib `tomllib`), with per-target SQLite state & migration, hard applicability pre-filtering + explicit `--arxiv-id` refusal (`--force` override), per-target classic-paper backlogs (`backlog.txt`, max 1/night when scouting finds 0 new papers), multi-seed mean WIN evaluation, mandatory harness & dataset SHA-256 verification, Linux Bubblewrap (`bwrap --unshare-all --new-session --clearenv --size 256M --tmpfs /tmp`), `systemd-run --user --scope -p TasksMax=64`, `RLIMIT_AS` + `RLIMIT_FSIZE`, minimal CPU PyTorch venv, `O_NOFOLLOW` + 1 MB regular-file + strict schema sanitization on host output reads (blocking symlink exfiltration), early AST sanity checks, streaming 240 s-timeout code generation, anti-repetition loop breakers, isolated `git worktree` experiment branches, local Markdown morning reports, saved Chat summaries, and a Streamlit UI with target picker, live progress, experiment leaderboard (`WIN (needs diff review)`), learning curves, and unified diff viewer.

### Changes on 11 December 2026

- **Clickable `+N more` sources during live turns:** replaced the static `+N more` text in `Working…` status rows with a pure client-side HTML `<details>`/`<summary>` disclosure (`render.found_line` + `FOUND_SOURCES_CSS`) so remaining links and files expand/collapse inline without rerunning or rolling back an active turn.
- **Deeper PDF & document reading:**
  - Question-targeted BM25 + page/section retrieval (`attachments.retrieve_document_passages`) across the full text of long attached documents with `[Document outline]`, plus automatic follow-up passage lookup (`search_attached_files`) in `answer` turns from `doc_extracts.json` (by SHA-256).
  - `[Page N]` tags and Markdown table extraction (`page.find_tables()`, empty gutter columns dropped) in `readers.py`, shared with `urlreader.py` (PDF cap raised to 35 MB); `/read https://arxiv.org/abs/<id>` automatically fetches full-paper HTML (`arxiv.org/html/<id>` with `<math alttext="…">` LaTeX preserved) and falls back to `/pdf/<id>.pdf`.
  - Multimodal PDF page snapshots (`select_pdf_page_images`) pass up to 2 rendered page PNGs to `MAIN_LLM` when a prompt asks about pages/figures/derivations or when pages contain garbled math glyphs (`has_garbled_math`) or dense diagrams.
  - Expanded chat attachments to `.tex`, `.md`, `.ipynb`, `.py`, `.json`, `.yaml`, and `.yml` with automatic `codeindex.redact()` secret scrubbing.
- **Extended research sources with strict URL/SSRF guards:**
  - **arXiv:** full abstracts (2,500 chars), `arxiv_read_paper` (BM25-ranked full-paper sections via `urlreader`), and `arxiv_citations` (Semantic Scholar references & citations, emitting `url` only for arXiv-verified papers).
  - **GitHub:** `github_code_search` and `github_read_file` (reads `README.md` or source files with secret redaction and path/secret-file blocking).
  - **YouTube:** `youtube_transcript` fetches English captions (translating non-English tracks when available) via `youtube-transcript-api` (falling back to the DNS-pinned `*.youtube.com` scraper only if the library isn't installed) and emits `&t=…s` deep links (`guards.norm_url` permits `t=\d+s?` only on already-allowed video IDs).
  - **`/web`:** drops bare root domains, reads up to 3 allowlisted academic venues (OpenReview API2 notes, PMLR/NeurIPS/ACL/CVF/JMLR proceedings, Hugging Face `/papers/…`) via `urlreader`, and re-verifies the post-redirect host stays allowlisted.
  - Multi-tool researcher loops (`MAX_TOOL_CALLS = 4`) enforce per-run allow-listing (`_check_followup_tool_allowlist`) so secondary readers can only inspect papers, repos or videos already returned by search in that run.
  - Small-corpus (`N <= 2`) token-overlap fallback in `hybrid.KeywordIndex.top()` when BM25Okapi IDF hits zero.
- **Persistent Sources & Trace UI, PDF preview & Save to Notes:**
  - `runner.run_turn` persists a URL-verified `trace` on each saved `AIMessage`, powering the unified **🔗 Sources & Research Trace** drawer (grouped **Papers / GitHub / Videos / Web**, **Your Notes & Code** with page/line citations, **Attached Files**, and a **Trace** tab with step timings and expandable `+N more` rows).
  - Added inline **👁 Preview** (`@st.dialog` PyMuPDF page viewer + extracted page text/tables) and one-click **📥 Save to Notes** (`attachments.promote_to_notes` → `<DOCS_DIR>/Imported` + ChromaDB upsert).
- **Dark / Light mode switcher:** one-click **☀️ Light mode / 🌙 Dark mode** toggle in the sidebar (`shared.theme_toggle` in `ui.py`) switches Streamlit's native `theme.base` across all pages and persists the choice in `~/.ml_researcher/ui_prefs.json`.
- **Background Agents (`🤖 Agents` page):** detached job runner (`ml_researcher/jobs.py`, `~/.ml_researcher/jobs.sqlite`) with 9 launchable agents (`ml_researcher/agents.py`): **Paper-to-Code Deep Dive**, **Code vs. Paper Auditor**, **Flashcard Maker**, **Literature & Gap Radar**, **Paper Comparator & Ablation Matrix**, **Weak-Spot Tutor**, **Lecture-to-Notes Synthesizer**, **Deep Fact & Math Verifier**, and **Minimal Repro & Sanity-Check Blueprint**; plus **Review & Flashcards** deck filtering, card browser, direct jump-to-deck, and Anki `.tsv` export (`study.add_flashcards`, `study.decks`, `study.weak_cards`, `study.to_anki_tsv`).

### Changes on 10 December 2026

- **Documents in questions:** PDF, Word (`.docx`, `.doc`) and PowerPoint (`.pptx`, `.ppt`) attachments in the web UI (**+** → **Add attachments**, drag and drop) and the terminal (`/file`), read with the notes readers, condensed when long, and handled as untrusted data (see [Documents & code files in questions](#documents--code-files-in-questions)).
- `readers.read_file` now reads every format through `read_sections`; `read_sections` takes `max_vision_pages` to bound vision calls; legacy `.doc` falls back to LibreOffice when `antiword` can't read it.
- **Realistic eval** (`realistic.py`) and its review (see Evaluation).

### Changes on 6 December 2026

- **Section-aware chunking:** heading breadcrumbs in every chunk's embedding, equations and code blocks kept whole, `ingest --force` (see [Index your notes](#1-index-your-notes)). Only files indexed or re-indexed from now on get it.
- **Batched embeddings** (`EMBED_BATCH`) with automatic fallback to one chunk per request: `gemini-embedding-2` returns a single vector for a list of texts, so it runs unbatched.
- **Keyword index** cached per process and rebuilt only on a chunk-count change, this process's own writes, or (since December 2026) a finished ingest run (see [Performance](#performance)); BM25-only hits are fetched from Chroma instead of keeping every chunk's text in memory.
- **Wider passages on by default** (`NEIGHBOR_HITS=2`).
- **Lazy start-up:** models, the sandbox and the Google client are created on first use.
- **Safer files:** caches, the memory profile and document summaries are written atomically (temp file + rename) and an unreadable JSON file is treated as empty instead of crashing start-up; memory reads and deletes share its lock.
- **Prompt cache:** only a permanent rejection (400, e.g. under the 4,096-token minimum) blocks a key from retrying; 429s and network errors don't. Expired entries are evicted, and the turn's findings cache is deleted even when the synthesizer fails.
- **Link guards:** an allowed bare domain (`https://huggingface.co`) no longer unlocks every page on that site, only repo-like paths below an allowed link do. Repeated arXiv/GitHub queries are compared with their quotes and field prefixes kept, so relaxing `ti:"flow matching"` to `ti:flow matching` counts as a new search. Web-search redirects are only resolved for Google's redirect hosts, without downloading the target.
- **Math check:** triggers on 3 or more real display-equation blocks (code blocks don't count), and links in its section pass the same link guard as the reply.
- **Code index:** decorated functions and classes keep their decorators, and a large class's header chunk keeps its fields.
- **Monitoring page:** the log is read incrementally (rotated files once, the active file from where it stopped) instead of re-parsing up to 60 MB every 30 s; `math_check` counts as a write step.
- **Sidebar memories** render as Markdown with math, without raw HTML.

## Performance

**The app itself** (24 December 2026, WSL2 laptop, project on the Linux drive, 3 runs each, 44k note chunks, without model or network calls). "Before" is the version of 23 December:

| | Before | Now |
|---|---|---|
| Launch until the page is ready, `streamlit run ui.py` | 15.4–21.9 s | 3.6–5.0 s |
| Launch until the page is ready, `python start.py` | – | 2.9–3.6 s |
| One click (median) | 2.75 s | 0.25–0.28 s |
| First notes search | 10.0–15.9 s | 5.4–6.1 s |
| Later notes searches | 76–98 ms | 14–23 ms |
| Memory with the page open | about 835 MB | about 200 MB |
| Memory of a process that has searched the notes | about 1,550 MB | about 600 MB |
| Ingest of 14 test PDFs (`FILE_WORKERS=3`) | 55–57 s | 34–41 s |

The app grows once you ask questions, to about 1 GB. A project folder on a Windows drive (`/mnt/…`) starts more slowly; that wasn't measured.

The rest of this section was measured on 29 October 2026 with `log_report`, on the same kind of setup, with `gemini-3.8-flash` as the main model and `gemini-3.5-flash-lite` for the researchers. These are small samples, so treat them as rough guides, not benchmarks.

**Chat turns** (latency is the whole turn; TTFT is time to the first token of the reply; TPOT is time per reply token after that):

| Route | Turns | Latency p50 / p95 | TTFT p50 / p95 | TPOT p50 / p95 |
|---|---|---|---|---|
| Research (new topic, the 4 sources of the time) | 4 | 63 s / 111 s | 51 s / 100 s | 7.4 / 8.8 ms |
| Answer (follow-up, no search) | 14 | 15 s / 164 s* | 14 s / 164 s* | 6.4 / 11.4 ms |

\* The follow-up p95 comes from the WSL network stall described under [Troubleshooting](#troubleshooting): the router waited 60–120 s for a connection. Without stalls, follow-ups take 4–15 s.

**Time per step**, across all turns:

| Step | p50 | p95 |
|---|---|---|
| router | 3.4 s | 61 s* |
| planner | 3.2 s | 5.6 s |
| arXiv / GitHub / YouTube researcher | 5.7 / 6.3 / 6.3 s | 9.0 / 8.0 / 9.7 s |
| notes researcher | 10.6 s | 14.8 s |
| synthesizer | 42 s | 93 s |
| answer | 10 s | 104 s* |

The researchers run in parallel (four at the time of measuring; the code and web researchers came later), so the research phase takes about as long as the slowest one, roughly 10–15 s. Most of a research turn is the synthesizer reasoning before it writes, which accounts for about 90% of its output tokens.

**Indexing** (`FILE_WORKERS=3`, `EMBED_WORKERS=4`): in the first 90 minutes of a full run, 644 files were processed: 640 indexed, 4 with no text, none failed.
- p50: 5.8 s per file. Most are short papers and notes.
- p95: 158 s per file.
- max: 286 s per file, for long PDFs with many figures sent for captioning.

Files are processed smallest first, so the files left at the end take longest. Daily incremental runs only touch changed files and usually finish in about a minute.

**Keyword index (BM25):** built from every stored chunk (about 5 s for the 44k-chunk notes index) and saved next to the database (`<collection>.bm25/` in `CHROMA_DIR`), so a restart loads it in about 0.1 s. A saved copy is used only if it matches the database and its SHA-256 checksums; otherwise it is built again. A process looks for a newer one only when the chunk count changes, it wrote to that index itself, or an ingest run (`ingest`, also one stopped with Ctrl-C) has ended since; writes to other collections in the same Chroma database (long-term memory updates on every turn) don't count. Each run updates a small marker file per collection (`<collection>.ingested.json` in `CHROMA_DIR`) once, at its end, so a running app picks up edits that leave the chunk count unchanged without rebuilding for every file. The run then saves the new keyword index, so the next search only has to load it. A run that is killed outright leaves no mark; the next run does.

## Linting

Configured in `pyproject.toml`: [ruff](https://docs.astral.sh/ruff/), with a 120-character line limit. Besides style, it checks for common bugs, unused or unsorted imports, and outdated syntax.

```bash
ruff check .          # report problems
ruff check . --fix    # apply the safe automatic fixes
ruff format --diff .  # preview formatting changes (ruff format . applies them)
```

## Project layout

**Apps**

| Path | What it does |
|---|---|
| `ui.py` | Streamlit entry point (`streamlit run ui.py`): enforces `require_login()`, registers the six pages, renders sidebar Sign out, and keeps the sidebar's collapse button visible |
| `start.py` | faster start (`python start.py [Streamlit options]`): checks login configuration before non-loopback binds and loads libraries while the browser opens the page |
| `app_pages/login.py`, `ml_researcher/auth.py` | single-user login page, sidebar Sign out button, scrypt password hashing CLI (`python -m ml_researcher.auth set-password`), cross-process lockout rate limiter, and fail-closed network guard |
| `app_pages/researcher.py` | the **Researcher** page: streaming replies, ⏹ Stop, copy/PDF buttons, ↑/↓ prompt history, LaTeX rendering, conversations and Ctrl+K search in the sidebar, image/document/code attachments, inline PDF page preview, Save to Notes, persistent **Sources & Research Trace**, and the brief audit |
| `app_pages/digest.py` | the **Digest** page: morning shortlist of ML papers & verified lab blogs, date picker, Saved for later tab, feedback toggles, escaped `render.plain()` cards, arXiv-only Deep dive / Flashcards prefills, and detached Run now / Cancel controls |
| `app_pages/agents.py` | the **Agents** page: launch any of the 9 background research & flashcard agents, monitor/cancel live jobs, preview flashcards, export Anki TSV, and open reports in Researcher |
| `app_pages/lab.py` | the **Nightly Lab** page: launch sandboxed CPU A/B paper experiments on the built-in or your own targets, import targets from GitHub, track live runs, view the leaderboard, compare Baseline vs Variant learning curves & `model.py` diffs, and download morning reports |
| `app_pages/review.py` | the **Review** page: spaced repetition over the briefs' Self-test questions and generated flashcards |
| `app_pages/shared.py` | the conversation store + graph shared by the pages (one per app process) |
| `app_pages/first_load.py`, `module_check.py` | loading the first page's libraries once, with garbage collection paused; a cheaper version of Streamlit's check for edited files |
| `ml_researcher/chat.py` | terminal chat |
| `ml_researcher/memory.py` | long-term memory (Generative Agents): memories in Chroma, the key-value profile, recall by recency + importance + relevance, extraction after each turn, reflection, `/remember` |
| `ml_researcher/conversations.py` | conversation storage: pruning checkpoint history, deleting a conversation, message search (contentless SQLite FTS5 index), finding and removing unanswered questions; `--compact` for the one-time shrink |
| `ml_researcher/runner.py` | runs one turn: streaming, cancellation, telemetry (latency, TTFT, TPOT, tokens) |
| `ml_researcher/stt.py` | voice input: local speech-to-text on the CPU, model download and checks |
| `ml_researcher/lazy.py`, `light_imports.py` | import heavy libraries on first use; leave out large library parts the app never uses |

**Agent**

| Path | What it does |
|---|---|
| `ml_researcher/graph.py` | the agent graph: router, planner, guarded researchers, reviewer and follow-ups, Python checks, synthesizer, answer |
| `ml_researcher/agents.py`, `jobs.py` | launchable background agents (9 agents) and SQLite detached job runner |
| `ml_researcher/digest.py`, `digest_sources.py`, `digest_launcher.py` | Nightly Digest: fixed arXiv / HF Daily Papers / 10 verified RSS/Atom fetchers (`urlreader` + `defusedxml`), BM25 pre-filter, injection quarantine, ≤3-call model triage & write-up, SQLite/Markdown/Chat persistence, and isolated worker launcher |
| `ml_researcher/lab.py`, `lab_sandbox.py`, `lab_backlog.py`, `lab_targets/` | Nightly Architecture Lab: multi-target manifests (`nanogpt_shakespeare`, `tiny_vit_cifar`), read-only GitHub repo → past-paper backlog discovery, classic-paper backlogs, hard applicability pre-filter, AST + zero-network `bwrap` sandbox with SHA-256 hash verification, multi-seed A/B training, git worktree branching, morning reports |
| `ml_researcher/budget.py` | fits several texts into one character budget, each with a fair share (Python checks, background agents, history fallback) |
| `ml_researcher/prompts.md` | **every prompt the agent sends to a model**, in one file: edit here, restart the app |
| `ml_researcher/prompts.py` | loads `prompts.md`; `prompt("NAME", **values)` fills `{placeholders}` |
| `ml_researcher/guards.py` | hashes for tool calls, results and follow-ups (repeat and progress detection); link filter; injection check |
| `ml_researcher/tools.py` | search and deep-reader tools: arXiv (search, full-paper section reader, citation graph), your notes, your code, GitHub (repo search, code search, file/README reader with redaction), YouTube (search, timestamped transcripts) |
| `ml_researcher/websearch.py` | `/web` search: Gemini Google Search as a source finder; domain/path allowlist, arXiv-API verification, and safe venue reading (OpenReview, NeurIPS/PMLR/ACL/CVF/JMLR, HF papers) |
| `ml_researcher/urlreader.py` | `/read <url>`: fetch one user-given page or PDF as text (HTTPS, DNS-pinned public addresses only, 10/35 MB caps, LaTeX `<math>` preservation, auto arXiv HTML/PDF full-text) |

**Models: provider-agnostic, each provider behind its own adapter**

| Path | What it does |
|---|---|
| `ml_researcher/llm.py` | chat models: `chat_model("provider:model", effort)` for Gemini (Vertex AI) or Claude, plus `genai_client()` for paced Vertex `google-genai` calls; one `effort` setting mapped to each provider; one shared Google sign-in; silence timeouts, retries, idle connections closed after 20 s, every Gemini HTTP attempt (retries too) paced through an httpx request hook |
| `ml_researcher/imagegen.py` | opt-in `/imagine <description>` AI illustrations via Vertex Gemini: cross-process file-locked daily cap, ≤1 retry on 429/503, Pillow bomb/dimension/MIME validation + clean PNG re-encode into `~/.ml_researcher/generated/`, `_in_generated` path guard, and link-free captions |
| `ml_researcher/sandbox.py` | `CodeSandbox` interface for Python checks: Gemini or Claude **hosted** code execution, or none; code never runs locally |
| `ml_researcher/cache.py` | prompt caching per provider: Gemini explicit caches (only above Vertex's 4,096-token minimum) or Claude `cache_control` breakpoints |
| `ml_researcher/ratelimit.py` | pacing for every model call: each process's own pace (`LLM_RPS`, or `BATCH_RPS` for batch jobs) plus one combined limit across all processes (a file-locked shared timeline); also keeps calls to Cohere, arXiv, YouTube and the other research APIs apart across processes |
| `ml_researcher/activity.py` | your W&B runs, GitHub activity and local git history, read-only (W&B and GitHub through their MCP servers) |
| `ml_researcher/mcp_server.py` | the notes and code searches as read-only MCP tools for other AI apps on this computer (stdin/stdout, no port) |
| `ml_researcher/config.py` | all settings, read from `.env` |

**Notes search and ingestion**

| Path | What it does |
|---|---|
| `ml_researcher/ingest.py` | indexing pipeline (LangGraph map-reduce over files), incremental by modification time; `--code` indexes your code |
| `ml_researcher/codeindex.py` | your code as a separate index: structure-aware chunks, secret-file skipping and redaction; live exact-text search of the files on disk |
| `ml_researcher/readers.py` | PDF (`[Page N]`, Markdown tables, garbled-math detection, page PNG rendering), DOCX, PPTX, Markdown, LaTeX, Jupyter, Python and JSON/YAML readers with section breadcrumbs; whole-equation/code chunking |
| `ml_researcher/pdfworker.py` | reads PDFs in helper processes with a time and memory limit, so a bad PDF can't take the app down |
| `ml_researcher/attachments.py` | documents & code attached to questions: upload checks, temporary storage, cached extraction, question-targeted passage retrieval, multimodal PDF page snapshots, condensing, Save-to-Notes promotion, cleanup |
| `ml_researcher/realistic.py` | realistic retrieval eval: real queries, pooled judge labels as verbatim quotes, chunking-agnostic scoring |
| `ml_researcher/code_eval.py` | code search eval: definition and call-site queries from the AST, hand-written intent queries, path + symbol labels |
| `ml_researcher/vision.py` | image captions with any multimodal model (`VISION_MODEL`), with cache; saving, transcribing and deleting images attached to questions |
| `ml_researcher/export.py` | replies and whole conversations as PDF (pandoc + XeLaTeX), with fallbacks |
| `ml_researcher/study.py` | Self-test questions as review cards: extraction, SM-2 scheduling, model answers, answer checks |
| `ml_researcher/audit.py` | checks a brief's source claims against its findings |
| `ml_researcher/sources.py` | cited local files, URL classification/grouping and per-reply verified turn traces (for the persistent Sources & Research Trace panel) |
| `ml_researcher/context.py` | document summaries for contextual chunk headers (`CONTEXT_HEADERS`) |
| `ml_researcher/expand.py` | query rewrites for multi-query search (`MULTI_QUERY`) |
| `ml_researcher/embeddings.py` | Gemini embeddings, with retry, batching (with fallback) and a query-vector cache |
| `ml_researcher/store_chroma.py`, `hybrid.py` | local vector store; BM25 keyword search (with small-corpus overlap fallback) and rank fusion |
| `ml_researcher/bm25.py` | the compact keyword index, saved to disk with checksums; same scores as `rank_bm25` |
| `ml_researcher/chroma_peek.py`, `chroma_peek_helper.py` | chunk counts and file lists straight from Chroma's file, read-only and in a separate process, without loading the vector index |
| `ml_researcher/rerank.py` | Cohere reranker: 15 fused candidates down to the top 5; pauses for 15 minutes when the monthly limit is used up |
| `ml_researcher/store_rag.py`, `vectordb.py` | Vertex AI RAG Engine backend (optional); backend switch |
| `ml_researcher/render.py` | converts model Markdown and LaTeX into what Streamlit renders, `render.plain()` literal Markdown/HTML escaper, plus escaped HTML expandable `+N more` researcher source rows |

**Evaluation, monitoring and scripts**

| Path | What it does |
|---|---|
| `ml_researcher/evaluate.py` | golden-set builder; retrieval metrics (incl. multi-query modes and pilot indexes); DeepEval generation metrics (resumable); router regression set; brief audit |
| `tests/` | unit tests (`python -m pytest`), no network |
| `evals/router.jsonl` | labelled messages for the router regression set |
| `evals/golden.jsonl`, `evals/runs/` | the 100-question golden set, and every eval run's `summary.json` and `per_query.jsonl` |
| `ml_researcher/logging_config.py`, `log_report.py` | logging setup (local JSON file and Cloud Logging); local p50/p95 summary |
| `ml_researcher/log_data.py` | reads the local log into DataFrames (requests, steps, retried calls) for the dashboard |
| `app_pages/dashboard.py` | the **Dashboard** page: the local log dashboard |
| `scripts/setup_gcp_metrics.py` | Cloud Monitoring log-based metrics and dashboard |
| `scripts/daily_ingest.sh` | daily incremental re-index, run by Windows Task Scheduler |
| `scripts/nightly_lab.sh` | nightly sandboxed Architecture Lab run with `flock` locking, ready for Windows Task Scheduler / cron |
| `scripts/nightly_digest.sh` | nightly ML Digest run with `flock` locking and 30-day log rotation, ready for Windows Task Scheduler (06:00) / cron |
| `scripts/run_eval.sh` | generation eval as a detached, resumable batch job |
| `test_readers.py`, `inspect_db.py` | check what one file extracts to; inspect the index (with an optional test search) |

**Data on disk.** `~/.ml_researcher/` and `logs/` are created owner-only (`700`), since conversations and logs hold your questions. Upgrading from before November 2026, shrink the checkpoint file once, with the app stopped:

```bash
python -m ml_researcher.conversations --compact   # prune every conversation, VACUUM, folders 700 / files 600
```

It checks that every conversation's messages, summary and latest brief are unchanged before shrinking (57 MB → about 2 MB here), switches the file to incremental auto-vacuum so later prunes give space back, and deletes old `checkpoints.backup-*.sqlite` copies.

All runtime data lives in `~/.ml_researcher/`. The only exception is evaluation output, which is written to `evals/` in the project so it can be versioned.

| Path in `~/.ml_researcher/` | Holds |
|---|---|
| `chroma/` | the vector database (notes, code, memories) and the saved keyword indexes |
| `checkpoints.sqlite` | conversations and their stars |
| `study.sqlite`, `jobs.sqlite`, `digest.sqlite`, `lab.sqlite` | review cards, background agent runs, digests, Lab runs and results |
| `memory.json`, `ui_prefs.json`, `digest_interests.toml` | memory profile, Dark/Light choice, your Digest interests |
| `uploads/`, `tmp_files/`, `generated/` | images and documents attached to questions, `/imagine` pictures |
| `captions.json`, `doc_extracts.json`, `doc_context.json` | caches: image captions, text of attached documents, document summaries |
| `digests/`, `lab_reports/` | the digests and Lab reports as Markdown |
| `lab_repo/`, `lab_repos/`, `lab_targets/`, `lab_staged_targets/`, `lab_data/`, `lab_venv/` | Nightly Lab: experiment repositories, your own targets, drafts, datasets, Python environment |
| `models/` | the voice input model |
| `logs/`, `pacer.slot`, `imagegen_usage.json` | logs, the shared rate-limit clock, today's `/imagine` count |

## Troubleshooting

- **"Working…" with no step ticked, then `ReadTimeout`, or `RESOURCE_EXHAUSTED`.** Google's capacity for the model is stalled or busy, not the agent. `grep -h Retrying ~/.ml_researcher/logs/agent.jsonl | tail` shows the retries. Router failures now fall back to routing in code and busy brief/answer calls back off, but if every call stalls, wait a few minutes and resend. A turn you stop with ⏹ leaves the conversation unchanged.

- **Turns stall for 45–90 s at a step, then the retry answers in seconds.** The model is dropping requests: one attempt gets no reply at all, and the same request sent again works. The Dashboard's Reliability panel shows it as bursts of `ReadTimeout`. Confirm it outside the app with plain `curl` (no Python, no app code); `000` means no reply:
  ```bash
  TOKEN=$(python -c "import google.auth, google.auth.transport.requests as r; c,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform']); c.refresh(r.Request()); print(c.token)")
  MODEL=gemini-3.8-flash; GOOGLE_CLOUD_PROJECT=$(grep '^GOOGLE_CLOUD_PROJECT=' .env | cut -d= -f2)
  for i in $(seq 1 8); do curl -s -o /dev/null -m 30 -w "%{http_code} %{time_starttransfer}s\n" \
    -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -d '{"contents":[{"role":"user","parts":[{"text":"Say ok."}]}]}' \
    "https://aiplatform.googleapis.com/v1/projects/$GOOGLE_CLOUD_PROJECT/locations/global/publishers/google/models/$MODEL:generateContent" \
    || echo "no reply"; done
  ```
  On 1 November, 20–40% of `gemini-3.8-flash` requests were dropped from three different networks while `gemini-3.7-flash` and the 3.5–3.6 models dropped none. Google's status page stayed green. Switch the main model in `.env` to one that drops nothing, restart, and try the newer model again later. A real quota limit looks different: an instant `429 RESOURCE_EXHAUSTED`.
- **`403 PERMISSION_DENIED: Access requires an eligible paid billing account in a supported region`.** The model is gated: on 5 December 2026 `gemini-4-neon` returned this for a project on promotional credits, even though Model Garden lists it. Upgrading the billing account may move charges off your credits (Google's free-trial credit doesn't cover the Gemini platform for accounts that sign up or upgrade on or after 16 November 2026), so check **Billing → Credits** first. Switch `MAIN_MODEL` back to a Flash model.
- **Every turn fails with `429 RESOURCE_EXHAUSTED` on a newly released model.** New models often start with very little capacity for a project: on 5 December 2026 `gemini-4-hydrogen` refused most calls of each turn. Don't keep resending (each turn is several refused requests); switch back to a Flash model and try again in a few days, or check **IAM & Admin → Quotas** for the model's per-minute limit.
- **`Network is unreachable` (Errno 101) or `ConnectError` in the log.** The machine briefly had no route out; this comes from the Linux kernel, not from Google. If it keeps happening, restart WSL's network with `wsl --shutdown` in PowerShell.
- **`oauth2.googleapis.com ... Read timed out`** or "network error during authentication". The hourly renewal of your gcloud access token got no reply. Each try now waits at most 10 s, with 3 tries; after that the step fails with `Google sign-in timed out or failed after 3 tries`. The router falls back to routing in code; resend if a later step failed.
- **The first request after the app has been idle stalls for 60 or 120 s (WSL).** The stall happens while connecting over IPv6. Make the system prefer IPv4:
  ```bash
  echo "precedence ::ffff:0:0/96  100" | sudo tee -a /etc/gai.conf
  ```
- **`403 PERMISSION_DENIED`:** check `GOOGLE_CLOUD_PROJECT` and that the Vertex AI API is enabled.
- **Indexing is slow or runs out of memory:** close VS Code; its language server can use several GB of WSL's memory. Lower `FILE_WORKERS` if you see many `429` (rate limit) errors.
- **An ingest or attachment error mentions "the PDF reader".** Only that PDF failed:
  - *got stuck on this file (over 180 s on one page)* or *stopped unexpectedly*: the PDF library can't cope with the file. Saving a new copy from a PDF viewer (print to PDF) often helps.
  - *needed over 2,048 MB of memory for this file*: raise `PDF_MEMORY_MB` in `.env`. The limit is per helper, and ingest runs `FILE_WORKERS` of them at once.
- **Search results are ordered worse than usual and the log shows `rerank_error`.** The Cohere call failed, so search kept the fused order. If the monthly limit of a Trial key is used up, this lasts until the limit resets or you use another key.
- **`chroma browse` shows nothing:** it can't read the database while an ingest is writing to it. Use `inspect_db.py`, or wait for the ingest to finish.

## License

[MIT](LICENSE): free to use, modify and distribute, with the copyright notice kept.
