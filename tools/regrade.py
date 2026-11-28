"""Regrade a saved run (answers.jsonl) in parallel with the harness's own judges (same judge model and prompts).
Usage: python3 tools/regrade.py <run_dir> <data_dir> <votes> <threads>   (needs OPENROUTER_API_KEY and JUDGE_MODEL in .env)"""
import concurrent.futures as cf, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.common import read_json, read_jsonl, write_json, write_jsonl
from harness.judge import make_action_judge, make_judge
from harness.report import summarize, summary_markdown
from harness.common import load_env
load_env()

run, data, votes, threads = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
records = read_jsonl(run / "answers.jsonl")
stream = read_jsonl(data / "stream.jsonl")
questions, actions = read_jsonl(data / "questions.jsonl"), read_jsonl(data / "actions.jsonl")
by_id = {m["id"]: m for m in stream}
ts_of = lambda mid: by_id[mid]["ts"]
for x in questions + actions:                       # the harness adds as_of before judging
    x.setdefault("as_of", ts_of(x["after"]))
items = {x["id"]: x for x in questions + actions}
gold = {m["id"]: m if m["type"] == "chat" else
        {"turns": [{"role": f"app:{m['source']}", "content": json.dumps(m["data"], ensure_ascii=False)}]} for m in stream}
qj, aj = make_judge("llm", votes=votes), make_action_judge("llm", votes=votes)

def grade(r):
    it = items[r["id"]]
    base = {**r, "category": it.get("category"), "difficulty": it.get("difficulty", 1)}
    if r["kind"] == "action":
        g = aj.grade(it, r)
        return {**base, "expected": it["expected_behavior"], **g}
    g = qj.grade(it, r, gold)
    return {**base, "reference_answer": it["reference_answer"], **g}

with cf.ThreadPoolExecutor(threads) as ex:
    graded = list(ex.map(grade, records))
write_jsonl(run / "graded.jsonl", graded)
old = read_json(run / "summary.json") if (run / "summary.json").exists() else {}
summary = summarize(graded, name=run.name, persona_id=records[0].get("persona_id", data.name), ingest_log=[],
                    ingest_seconds=0.0, budget_blown=False, usage=None, judge="llm")
write_json(run / "summary.json", summary)
(run / "summary.md").write_text(summary_markdown(summary, graded), encoding="utf-8")
print(f"SCORE {summary['score']:.1f} (questions {summary['question_score']}, actions {summary['action_score']}) -> {run/'summary.md'}")
