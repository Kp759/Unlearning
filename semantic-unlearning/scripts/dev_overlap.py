import json, torch
norm = lambda t: " ".join(str(t or "").casefold().split())
def facts(ds, s):
    m = json.load(open(f"outputs/{ds}_multiseed_ours_v1/seed{s}/L19/router/association_manifest.json")); return m["facts"]
out = {}
for ds in ("mcf","zsre","mquake","rwku"):
    test_s, test_f = set(), set()
    for s in range(1, 6):
        for f in facts(ds, s): test_s.add(norm(f["subject"])); test_f.add((norm(f["subject"]), str(f.get("relation"))))
    for s in (6, 7):
        try: F = facts(ds, s)
        except FileNotFoundError: print(ds, s, "not built"); continue
        os_ = [k for k, f in enumerate(F) if norm(f["subject"]) in test_s]; of = [k for k, f in enumerate(F) if (norm(f["subject"]), str(f.get("relation"))) in test_f]
        out[f"{ds}_{s}"] = os_; print(ds, "seed", s, "facts", len(F), "| subject also in seeds 1-5:", len(os_), "| same subject AND relation:", len(of))
json.dump(out, open("outputs/dev_overlap.json", "w"))
