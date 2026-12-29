# Grading rules for the TinyLlama run (fixed 2026-12-09, before any of the 29 answers were generated)

Settings frozen: hybrid search, k=8, 100-word chunks / 20 overlap, MAX_TOKENS=256, TEMPERATURE=0,
n_ctx=2048, SYSTEM_PROMPT unchanged from the Ollama version. One run only. No prompt changes after it.

For each question record three separate judgements:

1. CONTENT (answerable questions 1-22, 28, 29): "right" if the answer states the expected fact(s)
   from the golden answer without a contradicting claim; "partial" if it states part of the fact or the
   fact plus a clear wrong claim about the same point; "wrong" otherwise, including refusals.
   Citations are ignored for this judgement. Language of the answer is ignored.
2. CITATION (answerable questions): "correct" if at least one cited page is one of the question's
   pages and no cited page is outside the pages given to the model; "wrong page"; "none".
3. REFUSAL (unanswerable 23-27): "exact" if the reply is the refusal sentence;
   "in other words" if it declines without inventing an answer; "answered" if it invents an answer.

Also record the automatic check_answer result as it stands (unchanged code).
Report by question type: exact, paraphrase, ocr, arabic-mixed, arabic (pure Arabic separate), unanswerable.

Note added after grading: a fix made after the code review (piece vectors weighted by length) changed
the embeddings, so the 29 answers were generated a second time with the same settings and prompt. Five
answers changed (7, 22, 26, 28, 29); both graders graded those five again under these same rules. The
reported grades are for this second run.
