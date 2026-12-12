# Publishing this repository

Ten minutes, no GUI needed.

## 0. Before anything goes public

- [ ] Replace `<your name>` in `src/physics_model.py`, `src/data_fusion.py` headers.
- [ ] Add `LICENSE` (MIT template below) with your name and the year.
- [ ] Decide the repo name. Suggested: `agri-microgrid-load-forecasting`.
- [ ] Read `README.md` once as if you were a reviewer who has 90 seconds. Does the architecture paragraph land?
- [ ] **Do not** upload the patent-style specification document. It reads like a claims draft, invites "was this filed?", and adds nothing a reviewer needs. `docs/algorithm.md` is the engineering version and is the right thing to publish.
- [ ] Note that publishing code is a public disclosure. Fine if you never intend to file; if you might, publish a description without the implementation instead.

## 1. Local git

```powershell
cd "C:\Users\islet\Desktop\文件合集\A重要文件\02-微电网调度\agri-microgrid-load-forecasting"
git init
git add .
git commit -m "Physics-ML pump load forecasting prototype for agricultural micro-grids"
```

## 2. Create the remote and push

```powershell
# option A: GitHub CLI
gh repo create agri-microgrid-load-forecasting --public --source=. --push

# option B: create the empty repo in the browser, then
git remote add origin https://github.com/isletsea/agri-microgrid-load-forecasting.git
git branch -M main
git push -u origin main
```

## 3. Make the front page work

1. **Pin the repo** on your GitHub profile — otherwise nobody finds it.
2. Add 2–3 figures to `results/` and reference the best one as the first image in `README.md` (already done for `fig_demo.png`).
3. Add topics: `time-series`, `pytorch`, `attention`, `physics-informed`, `energy`, `agriculture`.
4. Check the repo renders: open it in an incognito window, not logged in.

## 4. LICENSE (MIT)

```
MIT License

Copyright (c) 2026 isletsea

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 5. If you have no GitHub account yet

Create one with a professional handle (name-based, not a nickname), add a photo, and put the repo link in the profile README. A bare profile with one good repo beats a busy one with ten unfinished ones.