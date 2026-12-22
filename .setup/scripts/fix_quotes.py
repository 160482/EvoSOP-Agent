"""一次性修复 generate_dataset.py 中文文本内的 ASCII 引号（两侧均为 CJK 的内层引号）。

按行内出现顺序交替替换为全角 “ / ”（内容中引号均为成对出现）。
结构性引号（字符串定界符）两侧不邻接 CJK，不会被匹配。
"""

import re
import sys
from pathlib import Path

CJK = r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u2014\u2026]"
pat = re.compile(rf'(?<={CJK})"(?={CJK})')

path = Path(sys.argv[1])
lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
total = 0
out = []
for line in lines:
    if not pat.search(line):
        out.append(line)
        continue
    n = [0]

    def rep(_m: re.Match) -> str:
        n[0] += 1
        return "\u201c" if n[0] % 2 == 1 else "\u201d"

    out.append(pat.sub(rep, line))
    total += n[0]

path.write_text("".join(out), encoding="utf-8")
print(f"fixed {total} inner quotes in {path}")
