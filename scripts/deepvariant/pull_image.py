"""Pull google/deepvariant:<tag> from Docker Hub into a plain rootfs directory (no Docker needed).

    python3 scripts/deepvariant/pull_image.py [ROOTFS] [TAG]     # default /agent/dv-root 1.10.0

Resumable: finished layers are recorded in <ROOTFS>.layers. Whiteouts are applied.
"""
import json, os, sys, subprocess, urllib.request, tarfile
REPO = "google/deepvariant"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/agent/dv-root"
TAG = sys.argv[2] if len(sys.argv) > 2 else "1.10.0"
TMP = OUT.rstrip("/") + ".pull"
os.makedirs(TMP, exist_ok=True)

class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(
            req, fp, code, msg, headers, newurl
        )

        if new is not None:
            if urllib.parse.urlparse(req.full_url).netloc != \
               urllib.parse.urlparse(newurl).netloc:
                new.remove_header("Authorization")

        return new
opener = urllib.request.build_opener(SafeRedirectHandler())

def tok():
    return json.load(urllib.request.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"))["token"]
def get(url, accept=None):
    h = {"Authorization": "Bearer " + tok()}
    if accept: h["Accept"] = accept
    return opener.open(urllib.request.Request(url, headers=h))
m = json.load(get(f"https://registry-1.docker.io/v2/{REPO}/manifests/{TAG}",
     "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.oci.image.index.v1+json"))
if "manifests" in m:
    d = [x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64"][0]["digest"]
    m = json.load(get(f"https://registry-1.docker.io/v2/{REPO}/manifests/{d}", "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json"))
cfg = json.load(get(f"https://registry-1.docker.io/v2/{REPO}/blobs/{m['config']['digest']}"))
json.dump(cfg, open(os.path.join(TMP, "config.json"), "w"), indent=1)
os.makedirs(OUT, exist_ok=True)
def _dl(l, f):
    with get(f"https://registry-1.docker.io/v2/{REPO}/blobs/{l['digest']}") as r, open(f, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b: break
            fh.write(b)
L = m["layers"]
print(len(L), "layers", sum(l["size"] for l in L) / 1e9, "GB", flush=True)
DONE = OUT.rstrip("/") + ".layers"
done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
for i, l in enumerate(L):
    if l["digest"] in done:
        print(f"layer {i+1} already done", flush=True); continue
    f = os.path.join(TMP, l["digest"][7:] + ".tgz")
    for attempt in range(5):
      if os.path.exists(f) and os.path.getsize(f) == l["size"]: break
      try:
        _dl(l, f)
      except Exception as ex:
        print("retry", i+1, repr(ex), flush=True)
    if os.path.getsize(f) != l["size"]: raise SystemExit(f"layer {i+1} download incomplete")
    # whiteouts
    names = subprocess.run(["tar", "tzf", f], capture_output=True, text=True).stdout.split("\n")
    for n in names:
        b = os.path.basename(n.rstrip("/"))
        if b == ".wh..wh..opq":
            d = os.path.join(OUT, os.path.dirname(n))
            if os.path.isdir(d): subprocess.run(["sh", "-c", f'rm -rf "{d}"/* "{d}"/.[!.]*'])
        elif b.startswith(".wh."):
            subprocess.run(["rm", "-rf", os.path.join(OUT, os.path.dirname(n), b[4:])])
    subprocess.run(["tar", "xzf", f, "-C", OUT, "--exclude=*/.wh.*", "--exclude=.wh.*", "--no-same-owner"], check=False)
    os.remove(f)
    open(DONE, "a").write(l["digest"] + "\n")
    print(f"layer {i+1}/{len(L)} {l['size']/1e6:.0f} MB", flush=True)
print("PULL_OK")
