"""Render saved rollout JSONL as an offline HTML report; never loads a model."""
import argparse
from collections import OrderedDict
from html import escape
import json
from pathlib import Path
import re


def display(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def render(source, output, run_id, exit_code=None):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No saved rollout answers: {source}")
    groups = OrderedDict()
    for index, row in enumerate(rows, 1):
        truth = row.get("gts", row.get("ground_truth"))
        key = (display(row["input"]), display(truth))
        groups.setdefault(key, []).append((index, row))

    nonzero = sum(float(row["score"]) != 0 for row in rows)
    varied = sum(len({float(row["score"]) for _, row in answers}) > 1 for answers in groups.values())
    cards = []
    for number, ((prompt, truth), answers) in enumerate(groups.items(), 1):
        samples = []
        for local_index, (index, row) in enumerate(answers, 1):
            score = float(row["score"])
            answer = display(row["output"])
            badge = "nonzero" if score != 0 else "zero"
            preview = " ".join(answer.split())[:180]
            samples.append(
                f'<details class="answer"><summary><span>回答 {local_index} · 原始记录 {index}</span>'
                f'<span class="badge {badge}">奖励 {score:g}</span>'
                f'<span class="preview">{escape(preview)}</span></summary>'
                f'<pre>{escape(answer)}</pre></details>'
            )
        cards.append(
            f'<section class="question" id="q{number}"><h2>题组 {number}'
            f'<span class="count">{len(answers)} 个回答</span></h2>'
            f'<details class="prompt" {"open" if number == 1 else ""}>'
            f'<summary>查看完整题目 / 输入提示词</summary><pre>{escape(prompt)}</pre></details>'
            f'<div class="truth"><strong>标准答案</strong><pre>{escape(truth)}</pre></div>'
            + "".join(samples) + '</section>'
        )

    status = "未提供退出码" if exit_code is None else f"进程退出码 {exit_code}"
    document = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>单步 Rollout 结果</title>
<style>
:root{color-scheme:light;font-family:system-ui,"Microsoft YaHei",sans-serif;color:#172d40;background:#f3f5f7}
*{box-sizing:border-box}body{margin:0}main{max-width:1060px;margin:auto;padding:32px 24px 64px}
header{margin-bottom:26px}.eyebrow{color:#356778;font-weight:650;font-size:13px;letter-spacing:.08em}
h1{font-size:30px;margin:10px 0}p{line-height:1.7}.meta{font-size:13px;color:#526471;overflow-wrap:anywhere}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin:22px 0}.stat{background:#fff;border:1px solid #dbe2e8;padding:14px 20px;border-radius:12px;min-width:145px}
.stat b{display:block;font-size:26px}.stat span{color:#526471;font-size:13px}
.question{background:#fff;border:1px solid #dbe2e8;border-radius:14px;padding:22px;margin:20px 0}
h2{font-size:19px;margin:0 0 16px}.count{font-weight:400;font-size:13px;color:#637785;margin-left:16px}
details summary{cursor:pointer;line-height:1.6}pre{font:14px/1.8 system-ui,"Microsoft YaHei",sans-serif;white-space:pre-wrap;overflow-wrap:anywhere;margin:10px 0 0}
.prompt{background:#f5f8fa;border-radius:8px;padding:12px 14px}.truth{padding:14px 0;color:#365765}.truth pre{display:inline;margin-left:12px}
.answer{border-top:1px solid #e2e8ed;padding:13px 0}.answer summary{display:list-item;font-size:14px}
.badge{font-size:12px;border-radius:20px;padding:3px 10px;margin-left:16px;white-space:nowrap}
.nonzero{color:#12614c;background:#e6f4ed}.zero{color:#626d76;background:#eff1f3}
.preview{display:block;color:#657582;font-size:13px;margin-top:5px}.answer[open] .preview{display:none}
.note{color:#647480;font-size:13px}footer{font-size:12px;color:#657582;overflow-wrap:anywhere}
@media(max-width:600px){main{padding:20px 12px}.question{padding:16px}.stat{min-width:125px;padding:12px}.badge{margin-left:8px}}
</style></head><body><main><header><div class="eyebrow">真实生成记录 · MXFP8 + RHT</div>
<h1>单步 Rollout 结果</h1>
<p class="meta">运行：RUN_ID<br>文件：SOURCE<br>STATUS</p>
<div class="stats"><div class="stat"><b>ROWS</b><span>保存的回答</span></div>
<div class="stat"><b>GROUPS</b><span>题组</span></div>
<div class="stat"><b>NONZERO</b><span>非零奖励回答</span></div>
<div class="stat"><b>VARIED</b><span>组内奖励不同的题组</span></div></div>
<p class="note">点击回答展开全文。输入保留原提示词；奖励沿用训练记录，非零奖励不等同于人工确认正确。此页不代表精度基准或训练验收。</p>
</header>CARDS<footer>数据来源：SOURCE。页面只读取已保存的 JSONL，不运行模型、不重新评分；没有外部脚本或资源。</footer></main></body></html>'''
    # Substitute only template tokens, never rescan inserted model text as a template.
    values = {
        "RUN_ID": escape(run_id), "SOURCE": escape(str(source)), "STATUS": escape(status),
        "ROWS": str(len(rows)), "GROUPS": str(len(groups)), "NONZERO": str(nonzero),
        "VARIED": str(varied), "CARDS": "".join(cards),
    }
    document = re.sub(r"\b(?:RUN_ID|SOURCE|STATUS|ROWS|GROUPS|NONZERO|VARIED|CARDS)\b", lambda m: values[m[0]], document)
    output.write_text(document, encoding="utf-8")
    print(f"ROLLOUT_REPORT {output}")
    print(json.dumps({"run": run_id, "source": str(source), "rows": len(rows),
                      "groups": len(groups), "nonzero_reward_rows": nonzero,
                      "reward_variation_groups": varied}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--case", help="Completed supervised smoke output directory")
    location.add_argument("--input", help="A saved rollout JSONL file")
    parser.add_argument("--output", help="HTML path; with --input only")
    parser.add_argument("--run-id", help="Explicit source run label; with --input only")
    args = parser.parse_args()
    if args.case:
        if args.output or args.run_id:
            parser.error("--output/--run-id require --input")
        case = Path(args.case).resolve()
        exit_code = int((case / "exit.code").read_text())
        if (case / "supervisor.exit").is_file():
            run = case
        else:
            lines = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", (case / "console.log").read_text(errors="replace")).splitlines()
            outputs = [line[8:].strip() for line in lines if line.startswith("Output: ")]
            if not outputs:
                raise ValueError("No Output run path in supervisor log")
            run = Path(outputs[-1]).resolve()
            if run.parent != case.parent:
                raise ValueError("Run must share the supervisor's runs directory")
        directory = run / "rollouts"
        if directory.resolve() != directory:
            raise ValueError("Rollout directory must not redirect outside the run")
        sources = sorted(directory.glob("*.jsonl"))
        if not sources:
            print(f"ROLLOUT_REPORT_UNAVAILABLE No saved JSONL in {directory}")
        for source in sources:
            if source.resolve().parent != directory:
                raise ValueError("Rollout source must stay inside the run")
            render(source, source.with_suffix(".html"), run.name, exit_code)
    else:
        source = Path(args.input).resolve()
        output = Path(args.output).resolve() if args.output else source.with_suffix(".html")
        if source == output:
            parser.error("Output must not overwrite the JSONL source")
        render(source, output, args.run_id or source.parent.parent.name)


if __name__ == "__main__":
    main()
