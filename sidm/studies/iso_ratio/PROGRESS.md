# Isolation-ratio study: progress

## Current state (2026-12-15)

- Branch `isoRatioStudy`, made from `systematicsStudy` at 44bff7f. The study is committed on it at
  0442243 (the module, notebooks 01 to 03, README, this log, the deck source), which is on origin,
  and the work that followed the review in the commit after it (2026-12-15), which the user pushes.
- The feedback of the ABCD transfer-factor study (2026-12-14) is implemented: the October split
  cited and compared like for like (notebook 02), the sources of a non-isolated muon pair named,
  and the simulation campaign `iso_ratio_v1` run, merged and read by the new `04_campaign.ipynb`,
  with its results in the README and in a deck of their own.
- Two decks: `slides/iso_ratio.tex` is the deck as reviewed on 2026-12-14 (22 pages, the source of
  0442243 with its date fixed), and `slides/iso_ratio_update.tex` the update that followed the
  review (14 pages), posted with `slides/mattermost_update.md`.
- The campaign's jobs ran the `iso_ratio_*` histograms and `abcd_axes` of
  `sidm/definitions/hists.py` as committed, with the collection `iso_ratio` and the config
  `condor/campaign_configs/iso_ratio_v1.yaml`.
- Campaign `iso_ratio_v1`: 2121 jobs, all DONE (4 skipped input files have no events), merged
  (198 samples) to `/store/user/scampbel/sidm_coffea_outputs/iso_ratio_v1`.
- Waiting on: the group, for the V+gamma sample (`ZGToLLG_01J_5f_lowMLL_lowGPt`, whose AODSIM is on
  tape only: a recall and two CRAB steps for LLP NanoAOD) and for a data version of the
  `iso_ratio_*` histograms (a data campaign needs their approval, and the regions would first be
  judged again in simulation at the binning of the new axes).
- Next steps: the user pushes (the Mattermost post points to the branch) and posts the update deck;
  the group decides on the data version and on V+gamma.
- How to resume: read `README.md`; run the notebooks in order (README, "How to run"), then rebuild
  the two decks.

## Log (newest first)

### 2026-12-15

- Split the deck in two at the user's request. `slides/iso_ratio.tex` is again the deck as reviewed
  on 2026-12-14 (the source of 0442243, with the date fixed to that day instead of `\today`); its 22
  pages match the copy that was passed on, pixel for pixel. `slides/iso_ratio_update.tex` holds only
  the work that followed the review (14 pages): what the last update found and the three points
  raised, the October split, the sources of the muon pair, the campaign and its results, next steps
  and a summary; backup: the simulated background and the 4mu leading LJ. The Mattermost post is
  now `slides/mattermost_update.md`, for the update. No overfull boxes; every page looked at.
- Committed the work that followed the review; the user pushes it. pylint on `hists.py` and the
  module: no errors; the new code adds warnings for the list defaults of `abcd_axes`, left as the
  campaign ran it.

### 2026-12-14

- Campaign `iso_ratio_v1` done (2121 jobs, none held or retried; 4 skipped input files have no
  events) and merged. Its regions reproduce notebook 03's simulated yields and effective events
  exactly. Notebook 04 (under a minute), 2mu2e: 92% of PD has a photon-only LJ (half prompt photons
  from radiation, half unmatched or non-prompt); the non-isolated muon pairs are b jets with both
  muons from b or c decays (73% of PP's region B, 62% of PD's; hadron flavour b 90% and 78%),
  mostly a cascade (61% of PP's B between 1.15 and 2.8 GeV, 9% in the J/psi window); the ratio is
  0.21 and 0.31 in b jets against 1.80 and 1.20 in light jets, and PD's B holds fewer b jets (78%
  against 90%). That is the direction of the data, but the simulation cannot test the size (PD over
  PP 1.24 +- 0.66), and PP's electron comes from a b or c decay in only 24% of the events. The LJ
  pT axis has at most 7 effective events in region A of a bin, too few for the pT question.
- Redrew the composition figures for the slide width (narrower panels, larger fonts, panel widths
  that fit the legends, the CMS label placed after the layout).
- Deck: the campaign frame moved next to the simulated background; new frames on the egamma-type
  LJ, the muon-type LJ and the flavour picture in simulation, a Next-steps frame and a 4mu backup
  frame; the summary updated. 29 pages, no overfull boxes, every page looked at.
- Feedback from the study of the ABCD transfer factors (sidm/studies/abcd_transfer on the
  branch abcd-transfer-demo): (1) its October split of PD measured the photon-only share in data
  (88%, 86-90% per region), so the deck cites it; (2) name the source of the non-isolated muon
  pair, since a muon-type LJ needs two muons (`muon_n >= 2`); (3) add a V+gamma sample.
- Compared with October like for like (notebook 02, section 2b): next to isolated egamma-type LJs
  (isolation below 0.25) the two agree (electron with missing hits x1.84 +- 0.34 here, x1.55-1.72
  in October; photon-only x2.33 +- 0.19 and x2.35). The electron classes reach PP's ratio only next
  to egamma-type LJs with isolation 0.5 or more (October's C/D, x0.98 +- 0.14), which the regions of
  the limits do not hold. No earlier number changed.
- Built and submitted the simulation campaign `iso_ratio_v1`: four `iso_ratio_*` histograms (LJ1
  origin; LJ0 muon origin and mass; DeepJet score and hadron flavour of LJ0's jet; LJ pT), the
  background of `systematics_v3` without DYJetsToMuMu, and the signal. Tested locally on a few
  files of signal, QCD and DY (no warnings, about 1 GB); pytest passed (216).
- V+gamma: `ZGToLLG_01J_5f_lowMLL_lowGPt` exists for 2018 UL, but its AODSIM (78.8M events, 28 TB,
  and an ext1 of 29 TB) is on tape only, and Run-2 LLP NanoAOD needs AODSIM. Left to the group.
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
