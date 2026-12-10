# Firefox Duplicate Finder

[Try the live Streamlit demo](https://firefox-duplicate-finder.streamlit.app/)

Paste a bug report into a Streamlit app and retrieve up to five related Firefox reports. Compare keyword search with semantic search on historical duplicate links.

## 1. Set up Python

The commands below use PowerShell and Python 3.11. Run them from this project directory.

```powershell
python -m venv .venv
$python = ".venv/Scripts/python.exe"
& $python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

## 2. Prepare the dataset

```powershell
& $python prepare_data.py
```

The script downloads the Firefox CSVs from GitBugs revision `7971db5` and writes `data/firefox.json`. That export contains 24,824 reports and 5,134 distinct undirected links after parsing. Some linked reports are outside the export. The source dataset is CC BY 4.0 and is attributed to Avinash Patil. [Firefox dataset files](https://huggingface.co/datasets/av9ash/GitBugs/tree/main/firefox), [GitBugs paper](https://arxiv.org/abs/2504.09651)

If you already downloaded both CSVs, use `prepare_data.py --raw-dir PATH`.

## 3. Build search artifacts

```powershell
& $python search.py
```

The keyword index uses unigram and bigram TF-IDF. The semantic index uses normalized MiniLM embeddings. Both rank by cosine similarity. MiniLM runs on CPU and truncates long inputs to 256 word pieces. The first build downloads model weights, then embeds the full corpus. Add `--keyword-only` for a faster first run. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## 4. Evaluate

```powershell
& $python evaluate.py --output results.json
```

TF-IDF is fit on reports before the chronological test cutoff at the 80th percentile. A test report can retrieve any report with a strictly earlier creation timestamp. Duplicate links are treated as undirected and direct. Linked queries with no eligible target are counted as exclusions.

Hit@5 measures how often the first five results contain at least one known match. Recall@5 averages the fraction of each query's eligible known matches retrieved. Both metrics are conditional on at least one known duplicate being available in the search corpus. Historical snapshots may include edits made after filing, and the published labels may omit valid duplicate pairs.

Use `--keyword-only` here as well if you only built the keyword index.

### Benchmark results

Of 1,060 linked test reports filed on or after January 31, 2024 at 22:27:41 UTC, 503 had an earlier linked report in the corpus.

| Search method | Hit@5 | Recall@5 |
| --- | ---: | ---: |
| TF-IDF | 31.0% (156/503) | 30.9% |
| MiniLM | 41.9% (211/503) | 41.7% |

MiniLM surfaced a known duplicate for 55 more queries, a gain of 10.9 percentage points. The [raw evaluation results](results.json) include the returned issue IDs.

- **Bug #1877978** describes tab previews pulling a background window forward. TF-IDF ranked the linked report about tab hover cards changing window order first. MiniLM missed it in its first five results.
- **Bug #1878515** describes spacing beside the Recent Browsing button. MiniLM ranked the more broadly worded linked report about spacing in a non-full window second. TF-IDF missed it.
- **Bug #1879471** and its linked report share an exact Firefox View test file path. TF-IDF ranked the linked report fourth. MiniLM missed it in its first five results.

## 5. Try the demo

```powershell
& $python -m streamlit run app.py
```

Load a historical example to search the reports that existed when it was filed. Paste a new report to search the full corpus. Each result links to its Bugzilla page.
