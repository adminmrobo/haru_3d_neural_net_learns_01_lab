"""index.html 만들기 — 틀에 실험 데이터·대사·그림·장면 코드를 넣는다.

순서 (저장소 맨 위 폴더에서)
  1) python3 tools/experiment.py      # data/nn_run.json (시드 0)
  2) python3 tools/sprites.py         # 캐릭터 팩 → data/sprites.json (../fruitfly-lab-expressions 필요)
  3) python3 tools/write_lines.py     # data/haru_lines.json · haru_exp.json · comic.json (대사 점검 포함)
  4) python3 tools/build_page.py      # index.html
"""
import json, os

run = json.load(open("data/nn_run.json", encoding="utf-8"))
sprites = open("data/sprites.json", encoding="utf-8").read()
s = open("tools/page_template.html", encoding="utf-8").read()
s = s.replace("__SCENES__", open("tools/scenes.js", encoding="utf-8").read())
s = s.replace("__HARU__", sprites)
s = s.replace("__DATA__", json.dumps(run, ensure_ascii=False, separators=(",", ":")))
lines = json.load(open("data/haru_lines.json", encoding="utf-8"))
comic = json.load(open("data/comic.json", encoding="utf-8"))            # 0번 파트: 만화로 보는 상황
lines = [{"t": comic["t"], "code": [], "lines": [[x, x] for x in comic["lines"]]}] + lines
exp = [comic["exp"]] + json.load(open("data/haru_exp.json", encoding="utf-8"))
comic["img"] = [x if os.path.exists(f"images/comic/{x}.webp") else None for x in comic["img"]]   # 아직 없는 그림은 표지로 대신
head = (f"const COMIC={json.dumps({k: comic[k] for k in ('img', 'faces', 'alt')}, ensure_ascii=False)},"
        f"COMIC_BASE='images/comic/',COVER_SRC='images/cover.webp';\n")
s = s.replace("__COMIC__", head + open("tools/comic.js", encoding="utf-8").read())
s = s.replace("__EXP__", json.dumps(exp))
E, H2, H3 = run["easy"], run["hard2"], run["hard3"]
f3 = lambda v: f"{v:.3f}"
cards = [
    {"name": "쉬운 메일", "val": f3(E["test"]), "note": f"퍼셉트론 · 기준선 {f3(E['base'])}", "col": "sum"},
    {"name": "틀리면 고친다", "val": f"{E['n_fix']}번", "note": f"{E['epochs']}바퀴 만에 틀린 메일 0통", "col": "vio"},
    {"name": "바닥 두 축", "val": f3(H2["gd_test"]), "note": f"어려운 메일 · 기준선 {f3(H2['base'])}", "col": "drop"},
    {"name": "세 축 + 표준화", "val": f3(H3["test"]), "note": "어려운 메일 · 글자 수를 더함", "col": "sum"},
    {"name": "원래 숫자 비용", "val": f3(H3["norm"]["raw_1"]["final"]), "note": "보폭 1 · 200걸음 · 튐", "col": "plain"},
    {"name": "표준화 비용", "val": f3(H3["norm"]["std_1"]["final"]), "note": "같은 보폭 · 200걸음", "col": "cyan"},
]
lab = "https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html"
end = {"title": "EP.11 CLEAR!", "sub": "곱하고 · 틀린 만큼 재고 · 눈금을 맞추는 세 가지 일을 모두 봤어요", "cards": cards,
       "line": "완주! 주판봇이 틀리면서 배웠어요. 칭찬받은 화면이 초록으로 빛나요!",
       "links": [["↺ 처음부터", ""], ["원작 6편 해설 ↗", "https://adminmrobo.github.io/deep_learning_00_neural_net_learns/"], ["2층 실험실 ↗", lab]],
       "alt": f"EP.11 클리어: 쉬운 메일 {f3(E['test'])}, {E['n_fix']}번 고침, 바닥 두 축 {f3(H2['gd_test'])}, 세 축 + 표준화 {f3(H3['test'])}, 비용 {f3(H3['norm']['raw_1']['final'])} → {f3(H3['norm']['std_1']['final'])}. 하루·주판봇·초파리가 차례로 인사합니다."}
s = s.replace("__END__", f"const END={json.dumps(end, ensure_ascii=False)};\n" + open("tools/end.js", encoding="utf-8").read())
s = s.replace("__SCRIPT__", json.dumps(lines, ensure_ascii=False, separators=(",", ":")))
open("index.html", "w", encoding="utf-8").write(s)
print("index.html", len(s.encode()), "bytes")
