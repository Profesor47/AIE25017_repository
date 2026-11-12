"""Zip the code Kaggle needs into dist/foleyscore-code.zip.

Upload that zip as a Kaggle Dataset named "foleyscore-code" (Kaggle unzips it),
then attach it to the notebooks in kaggle/.
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = "external/video-foley/"
INCLUDE = ["foleyscore", "configs", "kaggle", "tests", VF + "filelists", VF + "preprocess", VF + "tsn",
           VF + "RMS_ControlNet_Inference/AudioLDMControlNetInfer",
           "external/MMAudio/mmaudio", "external/MMAudio/LICENSE"] +     [VF + f for f in ("config.py", "criterion.py", "data_utils.py", "evaluate.py", "model.py", "util.py")]
SKIP = ("__pycache__", ".pytest_cache", ".ipynb_checkpoints")


def main():
    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    out = os.path.join(ROOT, "dist", "foleyscore-code.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for inc in INCLUDE:
            if os.path.isfile(os.path.join(ROOT, inc)):
                z.write(os.path.join(ROOT, inc), inc)
                n += 1
                continue
            for dp, dns, fns in os.walk(os.path.join(ROOT, inc)):
                dns[:] = [d for d in dns if d not in SKIP]
                for fn in fns:
                    if fn.endswith(".pyc"):
                        continue
                    p = os.path.join(dp, fn)
                    z.write(p, os.path.relpath(p, ROOT))
                    n += 1
                    if fn.endswith(".gz"):        # Kaggle unpacks .gz on upload; keep an untouched copy
                        z.write(p, os.path.relpath(p, ROOT) + ".bin")
                        n += 1
    print(f"wrote {out} ({n} files, {os.path.getsize(out) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
