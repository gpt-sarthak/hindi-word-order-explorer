# Design Questions — Hindi Word Order Explorer

Questions to resolve with the professor before building further.

---

## Output & Downloads

- Do we want users to download the CoNLL-U format of sentences they have submitted?
- Should the CoNLL-U output be shown as an inline table, a raw text block, or both?
- Do we want to support PTB (Penn Treebank bracket) format as a second export option?
- Should variant sentences also get their own CoNLL-U export, or only the reference parse?

---

## Sentence Filtering

- Do we want users to be able to bypass the filtering criteria (transitive, declarative, projective, subject+object preverbal)? For example, a "force analyze" option that still generates whatever variants it can.
- If a sentence fails filtering, should we show the partial parse anyway so the user can understand why?
- Are there specific construction types we want to support in the future that the current filter would block (e.g., negated sentences, questions, ditransitives)?

---

## File / Batch Upload

- Will there be a file upload feature where users submit multiple sentences at once?
- If yes, what is the maximum number of files allowed per session?
- What is the maximum number of sentences allowed per file?
- What input format do we accept — plain text (one sentence per line), CoNLL-U, or both?
- Should batch results be downloadable as a CSV? If so, which columns (scores only, or full variant breakdown)?
- Is there a timeout or queue for large batch jobs, or do we process synchronously?

---

## Deployment Model

- Do we want a public web portal (hosted, accessible via browser by anyone) or a Python library that researchers install locally with `pip install`?
- If a web portal: should it be open to the public or restricted to institutional logins (e.g., IITJ SSO)?
- If a library: do we ship the models with it, or require a separate `download_models` step?
- Do we need both — a hosted demo portal and an installable package?

---

## Infrastructure

- For scaling (more users, larger batch jobs), do we use IITJ compute resources or AWS?
- If IITJ: is there an existing server or HPC cluster we can deploy to? Who manages access?
- If AWS: do we keep the current Terraform-based on-demand EC2 pattern, or move to a persistent instance (ECS/EKS)?
- Who pays for cloud costs — project grant, department, or personal account?
- Should the models be versioned and swappable (e.g., upload a new LSTM without redeploying), or is the current fixed-model setup sufficient?

---

## Data & Privacy

- Are submitted sentences stored on the server (for logging, debugging, or future training data)?
- If yes, do users need to be informed or give consent?
- Is there a retention policy — how long do we keep submitted sentences?
- Should the corpus browser (features.parquet) remain publicly visible, or should access be restricted?

---

## Scope & Roadmap

- Is the primary audience other researchers replicating / extending the Ranjan & van Schijndel (2024) paper, or a broader NLP/linguistics audience?
- Do we eventually want users to upload their own language model or treebank to run the same pipeline on a different language?
- Is there a conference demo or paper submission deadline that sets a hard target date for a working version?
