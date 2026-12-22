"""TETR.IO のリプレイを、少しずつ取得する準備用の道具。標準ライブラリだけで動く。

  一覧: 公式の TETRA CHANNEL API（https://ch.tetr.io/api/）
  本体: inoue の公開 API（https://inoue.szy.lol/api/replay/<ID>）。inoue の実行ファイルは使わない。

  python -I fetch.py plan --users users.txt          一覧だけ取り、plan.json に書く（リプレイは取らない）
  python -I fetch.py get                             取る予定を表示するだけ（通信しない）
  python -I fetch.py get --max 20 --yes              20 件まで取る

決まり: 1 件ずつ、間を 3 秒以上あける。1 回 200 件まで。429・5xx・続けて 3 回の失敗で止まる。
保存先は git の対象外で、ユーザー名は画面・ファイル名・plan.json に出さない。取ったファイルは信用できないデータとして扱う。
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

LIST_API = "https://ch.tetr.io/api"
REPLAY_API = "https://inoue.szy.lol/api/replay"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "benchmarks", "results", "m2", "replay-inbox")
AGENT = "replay-fetch/1.0"
RUN_LIMIT, SIZE_LIMIT, MIN_DELAY = 200, 64 << 20, 3.0
ID = re.compile(r"[0-9a-zA-Z_-]{6,64}")
USER = re.compile(r"[0-9a-zA-Z_-]{3,32}")


class Stop(Exception):
    pass


def http_get(url, limit, session=None):
    headers = {"User-Agent": AGENT}
    if session:
        headers["X-Session-ID"] = session
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            body = r.read(limit + 1)
    except urllib.error.HTTPError as e:
        if e.code == 429 or e.code >= 500:
            raise Stop(f"HTTP {e.code}: サーバーの指示か不調です。時間をおいてください（Retry-After: {e.headers.get('Retry-After')}）")
        return e.code, b""
    if len(body) > limit:
        raise ValueError("大きすぎる応答")
    return 200, body


def check_replay(body):
    """ラウンドを持つ対戦リプレイだけを受け入れ、ラウンド数を返す。"""
    rounds = json.loads(body)["replay"]["rounds"]
    if not isinstance(rounds, list) or not rounds or not all(isinstance(r, list) for r in rounds):
        raise ValueError("ラウンドがない")
    return len(rounds)


def plan(a):
    with open(a.users, encoding="utf-8") as f:
        users = [x.strip().lower() for x in f if x.strip() and not x.startswith("#")]
    if not all(USER.fullmatch(u) for u in users):
        raise Stop("users.txt に使えない文字があります")
    session, seen, out, pruned = f"replay-fetch-{int(time.time())}", set(), [], 0
    for n, user in enumerate(users):
        after = None
        for page in range(a.pages):
            if n or page:
                time.sleep(a.delay)
            url = f"{a.list_api}/users/{user}/records/league/recent?limit=100" + (f"&after={after}" if after else "")
            status, body = http_get(url, SIZE_LIMIT, session)
            data = json.loads(body) if status == 200 else {}
            if not data.get("success"):
                print(f"{n + 1} 人目: 一覧を取れません（HTTP {status}）")
                break
            entries = data["data"]["entries"]
            for e in entries:
                rid = e.get("replayid")
                if e.get("stub") or not rid:
                    pruned += 1
                elif isinstance(rid, str) and ID.fullmatch(rid) and rid not in seen and str(e.get("ts", ""))[:10] >= a.since:
                    seen.add(rid)
                    out.append({"id": rid, "ts": str(e.get("ts", ""))[:19]})
            if len(entries) < 100:
                break
            p = entries[-1]["p"]
            after = f"{p['pri']}:{p['sec']}:{p['ter']}"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(sorted(out, key=lambda e: e["ts"]), f, indent=0)
    print(f"{len(users)} 人、取れるリプレイ {len(out)} 件、消えたもの {pruned} 件。リプレイはまだ取っていません。")


def get(a):
    with open(os.path.join(a.out, "plan.json"), encoding="utf-8") as f:
        todo = [e["id"] for e in json.load(f)]
    if not all(isinstance(x, str) and ID.fullmatch(x) for x in todo):
        raise Stop("plan.json の ID が不正です")
    left = [x for x in todo if not os.path.exists(os.path.join(a.out, x + ".ttrm"))]
    batch = left[:a.max]
    print(f"予定 {len(todo)} 件、未取得 {len(left)} 件、今回 {len(batch)} 件（約 {len(batch) * a.delay / 60:.1f} 分以上）")
    if not a.yes:
        print("--yes がないので、取得しません。")
        return
    ok = missing = failed = row = 0
    try:
        for i, rid in enumerate(batch):
            if i:
                time.sleep(a.delay)
            try:
                status, body = http_get(f"{a.replay_api}/{rid}", SIZE_LIMIT)
                if status == 404:
                    missing, row = missing + 1, 0
                    continue
                if status != 200:
                    raise ValueError(f"HTTP {status}")
                check_replay(body)
            except (ValueError, KeyError, TypeError, OSError) as e:
                failed, row = failed + 1, row + 1
                print(f"{i + 1} 件目: 失敗（{type(e).__name__}）")
                if row == 3:
                    raise Stop("続けて 3 回失敗しました")
                continue
            path = os.path.join(a.out, rid + ".ttrm")
            with open(path + ".part", "wb") as f:
                f.write(body)
            os.replace(path + ".part", path)
            ok, row = ok + 1, 0
    finally:
        print(f"保存 {ok} 件、見つからない {missing} 件、失敗 {failed} 件")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="TETR.IO のリプレイを少しずつ取得する")
    s = p.add_subparsers(dest="cmd", required=True)
    for name, run in (("plan", plan), ("get", get)):
        q = s.add_parser(name)
        q.set_defaults(run=run)
        q.add_argument("--out", default=OUT)
        q.add_argument("--delay", type=float, default=MIN_DELAY)
        q.add_argument("--list-api", default=LIST_API, help=argparse.SUPPRESS)
        q.add_argument("--replay-api", default=REPLAY_API, help=argparse.SUPPRESS)
    s.choices["plan"].add_argument("--users", required=True, help="1 行に 1 人のユーザー名")
    s.choices["plan"].add_argument("--pages", type=int, default=1, help="1 人あたりのページ数（1 ページ 100 件）")
    s.choices["plan"].add_argument("--since", default="", help="この日付以降だけ（YYYY-MM-DD）")
    s.choices["get"].add_argument("--max", type=int, default=20)
    s.choices["get"].add_argument("--yes", action="store_true")
    a = p.parse_args()
    local = all(x.startswith("http://127.0.0.1:") for x in (a.list_api, a.replay_api))
    if a.delay < MIN_DELAY and not local:
        p.error(f"--delay は {MIN_DELAY} 秒以上にしてください")
    if a.cmd == "get" and not 0 < a.max <= RUN_LIMIT:
        p.error(f"--max は 1〜{RUN_LIMIT} にしてください")
    try:
        a.run(a)
    except Stop as e:
        print("停止:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
