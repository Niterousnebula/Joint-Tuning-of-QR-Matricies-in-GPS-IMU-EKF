# Paper

Two versions of the same paper, *Joint tuning of the noise covariances of a GPS–IMU extended Kalman filter:
a benchmark of five black-box optimizers on eight drives*. The text is the same; only the template differs.

| Folder | Template | Main file |
|---|---|---|
| `elsevier/` | Elsevier CAS double column (`cas-dc.cls` v2.4), author–year citations | `main.tex` |
| `acm/` | ACM `acmart.cls` v2.22, `acmsmall` journal format, preprint (`nonacm`) | `main.tex` |
| `ieee/` | IEEE conference (`IEEEtran`): an earlier, shorter draft on five drives, not updated | `main.tex` |

Each folder is self-contained (class files, `refs.bib`, `figures/`), so it can be zipped or uploaded to
Overleaf on its own. Build:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`refs.bib` and `figures/` of `acm/` are copies of those in `elsevier/`: edit the Elsevier ones and copy them
over. The figures come from the results; run from the repository root:

```bash
python paper/elsevier/figures/make_convergence.py   # Fig. 3, convergence_8.pdf
python paper/elsevier/figures/make_tunnel.py        # Fig. 6, fig4_7_tunnel.pdf
```

The other figures are copied from `report/figures/` (`report/make_figures.py`).

Still to be added by the authors: the CRediT roles, emails and ORCIDs of each author, and confirmation of the
corresponding author. For an ACM submission, generate the CCS concepts with the ACM tool
(https://dl.acm.org/ccs) and set the journal's publication fields (see the comments at the top of
`acm/main.tex`).

`templates/` (ignored by git) holds the downloaded template distributions the class files came from.
