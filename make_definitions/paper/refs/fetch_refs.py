"""Fetch PubMed esummary records and format Vancouver references (authors up to 6, then et al.)."""
import json, subprocess, sys
PMIDS = ("38801518,29485925,25343828,30336845,28239173,26162677,22890468,34554658,24892770,35868537,40420108,37218683,39752664,27694465,36596836,38906912,38626948,31842878,26772608,18083464,27891652,25179855,34260843,29712648,22158435,38224968,28869251,37355415,36096176")
raw = subprocess.run(["curl", "-s", "-m", "60", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed"
                      f"&retmode=json&id={PMIDS}"], capture_output=True, text=True).stdout
d = json.loads(raw)["result"]
out = {}
for u in d["uids"]:
    r = d[u]
    au = [a["name"] for a in r["authors"] if a.get("authtype") == "Author"]
    auth = ", ".join(au[:6]) + (", et al" if len(au) > 6 else "")
    title = r["title"].rstrip(".")
    vol, iss, pg = r.get("volume", ""), r.get("issue", ""), r.get("pages", "")
    loc = f"{r['pubdate'][:4]};{vol}" + (f"({iss})" if iss else "") + (f":{pg}" if pg else "")
    eloc = [x["value"] for x in r.get("articleids", []) if x["idtype"] == "doi"]
    out[u] = f"{auth}. {title}. {r['source']}. {loc}. PMID: {u}."
json.dump(out, open("pubmed_refs.json", "w"), indent=1)
for k, v in out.items():
    print(v)
print(len(out), "of", len(PMIDS.split(",")))
