# Isolation-ratio study: progress

## Current state (2026-12-14)

- Branch `isoRatioStudy`, made from `systematicsStudy` at 44bff7f. The study is committed on it:
  the module, the three notebooks with their outputs, the README, this log, the deck source and the
  `.gitignore` of `slides/`. The deck PDF, its figures and number fragments (written by the
  notebooks) and the Mattermost text are not committed. The uncommitted change to
  `sidm/studies/systematics/PROGRESS.md` (the AN notes) came over from `systematicsStudy` with the
  working tree and is not part of this study.
- What exists: `iso_ratio_study.py`, the notebooks `01_safety_and_data`, `02_isolation_ratio` and
  `03_simulation` (all run, in that order), `README.md` (method and results), the deck
  `slides/iso_ratio.tex` (22 pages, built as `slides/iso_ratio.pdf`) and its Mattermost text
  `slides/mattermost.md`.
- Outputs on EOS, `/store/user/scampbel/sidm_coffea_outputs/iso_ratio_results/`: `safety.json`,
  `data_boxes.json` (the 38 data boxes, with the approvals and this use), `numbers_data.json`,
  `numbers_sim.json`.
- Waiting on: the user, to push the branch and send the deck to the group; the group,
  to decide whether to run the proposed simulation campaign (README, "Possible next steps") and
  whether the same histogram is wanted in data, which needs their approval.
- Next steps, if the campaign goes ahead: a new histogram in `sidm/definitions/hists.py` and its
  collection, a config `condor/campaign_configs/iso_ratio_v1.yaml` over the simulated background of
  `systematics_v3`, then a notebook `04_` that repeats the PP/PD tests per jet flavour and b-tag.
- How to resume: read `README.md`, run the three notebooks in order (README, "How to run"), then
  rebuild the deck.

## Log (newest first)

### 2026-12-14

- Committed the study on `isoRatioStudy` so that it can be pushed and passed on with the deck.
- Request: after the deck of 2026-11-25, the group asked for possible reasons why the 2mu2e
  isolation ratio is not flat across the validation regions (PD over PP 1.95) and falls with
  m_LJLJ in PP and PD, and why 4mu does not show the same, as back-up for the question of why 2mu2e
  cannot use the 4mu plane. The user asked for a separate branch from `systematicsStudy`, a study
  folder with notebooks, and a deck whose numbers and figures the notebooks reproduce.
- Data read: the 38 regions read before (`APPROVED`, records in `APPROVALS`), sliced along the
  other axes of the `abcd6d_*` histograms (`THIS_USE`). All 38 are safe in simulation at that
  binning (signal `systematics_v5`, background `systematics_v3`; largest signal 0.83 events in
  2mu2e DD C above 150 GeV). Region A of the signal plane above 150 GeV was not read.
- The numbers of the deck of 2026-11-25 are reproduced exactly (PD over PP 1.95 +- 0.12, Fisher
  p 5e-26; DP 0.99 +- 0.20; 4mu PD 1.37 +- 0.30), as is the closure below 150 GeV (2mu2e 2.92 +- 0.75,
  4mu 0.72 +- 0.18).
- Found: 89% of 2mu2e PD has a photon-only egamma-type LJ; the ratio rises from an electron with no
  missing hit (PP) to one or two missing hits (x1.56) and to photon-only LJs (x2.02); no other axis
  explains it (per-bin PD over PP 1.26 to 2.57); LJ0's own displacement changes nothing in either
  channel; 4mu PD had 84% power for 2mu2e's factor and lies 1.6 sigma below it, and the 4mu closure
  region lies 3.9 sigma below 2mu2e's. The fall with m_LJLJ is on the signal side only and comes from
  the least isolated LJ0; the histograms have no LJ pT axis to go further. Details in the README.
- Gotcha: the notebooks are written by a generator in the session's scratch area; edit the
  notebooks directly from now on.
