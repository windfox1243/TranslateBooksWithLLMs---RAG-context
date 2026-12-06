<div align="center">
  <h1>TBL - Translate Books with LLMs</h1>
</div>

<div align="center">

[![Download Windows](https://img.shields.io/badge/Download-Windows-blue?style=for-the-badge&logo=windows)](https://github.com/windfox1243/TranslateBooksWithLLMs---RAG-context/releases/latest/download/TranslateBook-Windows.zip) [![Download macOS Intel](https://img.shields.io/badge/Download-macOS%20Intel-black?style=for-the-badge&logo=apple)](https://github.com/windfox1243/TranslateBooksWithLLMs---RAG-context/releases/latest/download/TranslateBook-macOS-Intel.zip) [![Download macOS Apple Silicon](https://img.shields.io/badge/Download-macOS%20M1%2FM2%2FM3%2FM4-black?style=for-the-badge&logo=apple)](https://github.com/windfox1243/TranslateBooksWithLLMs---RAG-context/releases/latest/download/TranslateBook-macOS-AppleSilicon.zip)

</div>

A desktop app that translates **books**, **subtitles**, and **documents** with AI - local or cloud. Drop a file, pick a language, get the result.

**Formats:** EPUB, SRT, DOCX, TXT, Markdown, FB2

- **No size limit.** Process documents of any length - from a single page to thousand-page novels. The intelligent chunking system handles unlimited content while preserving context between segments.
- **Perfect preservation.** Your documents come out exactly as they went in: EPUB formatting, styles, and structure remain intact. SRT timecodes stay perfectly synchronized. Every tag, every timestamp, every formatting detail is preserved.
- **Resume anytime.** Interrupted translation? Pick up exactly where you left off. The checkpoint system saves progress automatically.
- **Markdown.** `.md` and `.markdown` files keep their structure byte for byte: heading, list and blockquote markers, indentation, table pipes, horizontal rules and front matter are never touched. Fenced and indented code blocks, inline code, link and image URLs and HTML are never sent to the model; link text, image alt text, headings, paragraphs, list items and table cells are translated. HTML blocks stay untranslated, and the refinement pass is not available for Markdown yet.
- **FictionBook (FB2).** `.fb2` files are translated into a new `.fb2`: body text, titles, epigraphs, poems, cites, tables, notes, the book title, annotation and keywords are translated, and `<lang>` is set to the target language. Ids, links and note references, images and embedded binaries, author names, document info and attributes are kept unchanged, as is the text of `<code>` and of note links. Files in any encoding declared in the XML header (windows-1251, UTF-8 with or without BOM) are read, and the output is always UTF-8. `.fb2.zip` archives are not read (unzip them first), and the refinement pass is not available for FB2 yet.

[<img width="867" height="861" alt="image" src="https://github.com/user-attachments/assets/3efcb2a4-e1f0-4d18-ac90-1068a694a2da">](https://github.com/user-attachments/assets/3efcb2a4-e1f0-4d18-ac90-1068a694a2da)

> **[Translation Quality Benchmarks](https://github.com/hydropix/TranslateBooksWithLLMs/wiki)** (upstream project) - Find the best model for your target language.

## About this fork

This is a fork of [hydropix/TranslateBooksWithLLMs](https://github.com/hydropix/TranslateBooksWithLLMs), whose author built the translator, the format pipelines and the benchmarks; credit for all of that is theirs. The fork adds what long novels need to stay consistent from the first chapter to the last:

- **Novel context.** Characters, genders, aliases, a glossary, directed forms of address and a relationship graph are extracted from the source as the book is translated, stored per job, and given to each chunk as the part of that context its scene needs.
- **Language packs.** Rules that only make sense for one target language, such as Vietnamese pronoun hierarchy, live in their own pack instead of in the generic engine. Vietnamese is the first pack.
- **Senior Editor.** An optional second model reviews each chunk against the source and repairs omissions, pronoun leaks and register mismatches with exact, located edits.
- **Cost presets.** `economy`, `balanced` and `quality` decide how many of those extra LLM calls a chunk may cost, and every job reports its calls per chunk when it ends.

The fork versions independently of upstream from 2.0.0 on. Report problems with it on [this fork's issue tracker](https://github.com/windfox1243/TranslateBooksWithLLMs---RAG-context/issues), not upstream's.

---

## Quick Start

1. **Download** the release for your platform (buttons above), or grab it from the [releases page](https://github.com/windfox1243/TranslateBooksWithLLMs---RAG-context/releases/latest).
2. **Extract** the archive.
3. **Run** `TranslateBook.exe` (Windows) or `./TranslateBook` (macOS).
4. **Open** http://localhost:5000 in your browser.

That's it. On first launch, you choose a translation provider:

- **Free & local** - Install [Ollama](https://ollama.com/) and pull a model (e.g. `ollama pull qwen3:14b`). Nothing leaves your machine.
- **Cloud (often free tier available)** - Paste an API key from one of the providers below.

> **Note:** First run creates a `TranslateBook_Data` folder with your settings.
>
> **macOS:** On first launch, go to **System Settings > Privacy & Security** and click **Open Anyway**.

---

## Providers

<p align="center">
<a href="https://ollama.com/"><img src="src/web/static/img/providers/ollama.png" alt="Ollama" height="32"></a>&nbsp;&nbsp;
<a href="https://poe.com/"><img src="src/web/static/img/providers/poe.png" alt="Poe" height="32"></a>&nbsp;&nbsp;
<a href="https://openrouter.ai/"><img src="src/web/static/img/providers/openrouter.png" alt="OpenRouter" height="32"></a>&nbsp;&nbsp;
<a href="https://openai.com/"><img src="src/web/static/img/providers/openai.png" alt="OpenAI" height="32"></a>&nbsp;&nbsp;
<a href="https://mistral.ai/"><img src="src/web/static/img/providers/mistral.png" alt="Mistral" height="32"></a>&nbsp;&nbsp;
<a href="https://www.deepseek.com/"><img src="src/web/static/img/providers/deepseek.png" alt="DeepSeek" height="32"></a>&nbsp;&nbsp;
<a href="https://deepmind.google/technologies/gemini/"><img src="src/web/static/img/providers/gemini.png" alt="Gemini" height="32"></a>&nbsp;&nbsp;
<a href="https://build.nvidia.com/"><img src="src/web/static/img/providers/nvidia.png" alt="NVIDIA NIM" height="32"></a>
</p>

| Provider | Type | Get started |
|----------|------|-------------|
| **DeepSeek** | Cloud | [platform.deepseek.com](https://platform.deepseek.com/api_keys) |
| **Gemini** | Cloud | [Google AI Studio](https://aistudio.google.com/apikey) |
| **Mistral** | Cloud | [console.mistral.ai](https://console.mistral.ai/api-keys) |
| **NVIDIA NIM** | Cloud | [build.nvidia.com](https://build.nvidia.com/) |
| **Ollama** | Local | [ollama.com](https://ollama.com/) |
| **OpenAI** | Cloud | [platform.openai.com](https://platform.openai.com/api-keys) |
| **OpenAI-Compatible** | Local (llama.cpp, LM Studio, vLLM, LocalAI...) | Point to your server's endpoint |
| **OpenRouter** | Cloud (200+ models) | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Poe** | Cloud (multi-model) | [poe.com/api_key](https://poe.com/api_key) |

See [docs/PROVIDERS.md](docs/PROVIDERS.md) for detailed setup instructions.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Ollama won't connect | Check Ollama is running, test `curl http://localhost:11434/api/tags` |
| Model not found | Run `ollama list`, then `ollama pull model-name` |

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for more solutions.

---

## Advanced

<details>
<summary><b>Install from source</b></summary>

**Prerequisites:** [Python 3.11 to 3.14](https://www.python.org/downloads/) (3.15 is not supported yet: the latest `python-dotenv` release does not support it), [Ollama](https://ollama.com/), [Git](https://git-scm.com/)

```bash
git clone https://github.com/windfox1243/TranslateBooksWithLLMs---RAG-context.git
cd TranslateBookWithLLM
ollama pull qwen3:14b    # Download a model

# Windows
start.bat

# Mac/Linux
chmod +x start.sh && ./start.sh
```

The web interface opens at **http://localhost:5000**.

</details>

<details>
<summary><b>Command line</b></summary>

```bash
# Basic (auto-generates "book (Chinese).epub")
python translate.py -i book.epub -sl English -tl Chinese

# With OpenRouter
python translate.py -i book.txt --provider openrouter \
    --openrouter_api_key YOUR_KEY -m anthropic/claude-sonnet-4 -tl French

# With OpenAI
python translate.py -i book.txt --provider openai \
    --openai_api_key YOUR_KEY -m gpt-4o -tl French

# With Gemini
python translate.py -i book.txt --provider gemini \
    --gemini_api_key YOUR_KEY -m gemini-3.6-flash -tl French

# With Mistral
python translate.py -i book.txt --provider mistral \
    --mistral_api_key YOUR_KEY -m mistral-large-latest -tl French

# With DeepSeek
python translate.py -i book.txt --provider deepseek \
    --deepseek_api_key YOUR_KEY -m deepseek-v4-pro -tl French

# With Poe
python translate.py -i book.txt --provider poe \
    --poe_api_key YOUR_KEY -m Claude-Sonnet-4 -tl French

# With NVIDIA NIM
python translate.py -i book.txt --provider nim \
    --nim_api_key YOUR_KEY -m meta/llama-3.1-8b-instruct -tl French

# With local OpenAI-compatible server (llama.cpp, LM Studio, vLLM, etc.)
python translate.py -i book.txt --provider openai \
    --api_endpoint http://localhost:8080/v1/chat/completions -m your-model -tl French
```

### Main options

| Option | Description | Default |
|--------|-------------|---------|
| `-i, --input` | Input file | Required |
| `-o, --output` | Output file | Auto: `{name} ({lang}).{ext}` |
| `-sl, --source_lang` | Source language | English |
| `-tl, --target_lang` | Target language | Chinese |
| `-m, --model` | Model name | qwen3:14b |
| `--provider` | ollama/openrouter/openai/gemini/mistral/deepseek/poe/nim | ollama |
| `--parallel` | Chunks translated concurrently (cloud only; Ollama stays at 1) | 1 |
| `--text-cleanup` | OCR/typographic cleanup | disabled |
| `--refine` | Second pass for literary polish | disabled |
| `--tts` | Generate audio (Edge-TTS) | disabled |

See [docs/CLI.md](docs/CLI.md) for all options (TTS voices, rates, formats, etc.).

</details>

<details>
    <summary><b>Configuration (.env)</b></summary>

Generate a compact `.env`, then edit it. Use `.env.example` only when you want
the full option reference:

```bash
python -m src.utils.env_helper create
```

The generated file is intentionally short:

```bash
# TranslateBook configuration. Full reference: .env.example
LLM_PROVIDER=ollama
DEFAULT_MODEL=qwen3:14b
API_ENDPOINT=http://localhost:11434/api/generate
MAX_TOKENS_PER_CHUNK=450
NOVEL_CONTEXT_PROMPT_MAX_TOKENS=3000
NOVEL_CONTEXT_UPDATE_INTERVAL=1
NOVEL_CONTEXT_SOURCE_MEMORY_CHARS=6000
GEMINI_API_KEY=
OPENAI_API_KEY=
OPENROUTER_API_KEY=
```

**Faster on cloud providers?** Set `PARALLEL_TRANSLATIONS` (or `--parallel N`, or the "Parallel requests" field in the web UI) above 1 to translate several chunks at once. Local providers (Ollama) ignore it since a single instance serializes requests. Higher values are faster but can hit provider rate limits.

**Using auto novel context?** The full context file remains editable and durable, but prompts receive only scene-relevant accepted context so the system prompt stays cacheable. Selection is always active; `NOVEL_CONTEXT_PROMPT_MAX_TOKENS` caps the selected bundle, which is what makes ranking and the dynamic-state budget reserve bite - the default 3000 leaves room for a crowded scene, and `0` turns the cap off entirely. Keep `NOVEL_CONTEXT_UPDATE_INTERVAL=1` for maximum consistency, or raise it to reduce extra context-analysis calls. `NOVEL_CONTEXT_SOURCE_MEMORY_CHARS` gives the analyzer a bounded tail of previous source chunks so facts split across chunk boundaries can still be resolved.

**Multiple API keys?** Any `*_API_KEY` variable accepts a comma-separated list (e.g. `GEMINI_API_KEY=key1,key2,key3`). The system rotates between keys automatically when one hits a rate limit - useful to chain free-tier accounts. See [docs/API_KEY_ROTATION.md](docs/API_KEY_ROTATION.md).

**Long jobs?** Get a push notification on your phone (via ntfy), Discord, Slack, gotify, or any HTTP endpoint when a translation finishes. Set `NOTIFY_WEBHOOK_URL` in `.env`. See [docs/NOTIFICATIONS.md](docs/NOTIFICATIONS.md).

</details>

<details>
<summary><b>Docker</b></summary>

```bash
docker build -t translatebook .
docker run -p 5000:5000 -v $(pwd)/translated_files:/app/translated_files translatebook
```

See [docs/DOCKER.md](docs/DOCKER.md) for more options.

</details>

---

## Documentation

| Guide | Description |
|-------|-------------|
| [docs/PROVIDERS.md](docs/PROVIDERS.md) | Detailed provider setup (Ollama, LM Studio, OpenRouter, OpenAI, Gemini) |
| [docs/API_KEY_ROTATION.md](docs/API_KEY_ROTATION.md) | Use multiple API keys per provider with automatic failover on rate-limit |
| [docs/NOTIFICATIONS.md](docs/NOTIFICATIONS.md) | Webhook notifications on completion (ntfy, gotify, Discord, Slack, custom) |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | Force consistent term translations across a book (Web UI + CLI, auto-extract via NER) |
| [docs/CLI.md](docs/CLI.md) | Complete CLI reference |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Problem solutions |
| [docs/DOCKER.md](docs/DOCKER.md) | Docker deployment guide |

---

## Star History

<a href="https://www.star-history.com/#hydropix/TranslateBooksWithLLMs&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=hydropix/TranslateBooksWithLLMs&type=Date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=hydropix/TranslateBooksWithLLMs&type=Date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=hydropix/TranslateBooksWithLLMs&type=Date&legend=top-left" />
 </picture>
</a>

---

## Support

If TBL saves you time, you can support its development on Ko-fi:

<a href="https://ko-fi.com/Y1M021FYBG" target="_blank"><img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Support me on Ko-fi" height="36"></a>

---

**License:** AGPL-3.0
