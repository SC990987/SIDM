# Isolation ratio of the validation regions

Why the isolation ratio of the muon-type lepton jet (LJ) in the 2mu2e validation regions (VRs)
depends on the displacement of the egamma-type LJ and falls with m_LJLJ, and why the 4mu regions do
not show the same. This is back-up for the choice of the ABCD planes. 4mu uses the
isolation-displacement plane because it puts events in regions C and D. 2mu2e keeps the
isolation-|dphi| plane because the isolation-displacement plane failed its tests there: in the tests
of 2026-11-25, PD over PP was 1.95 +- 0.12, and the closure test below 150 GeV gave 2.92 +- 0.75.

## Definitions

- LJ0 is the muon-type LJ in 2mu2e and the leading LJ in 4mu; LJ1 is the other one. The isolation
  ratio is LJ0's isolated over non-isolated count: A/B on the signal side of |dphi|, C/D on the
  control side. The ratio of two sets' isolation ratios is an odds ratio.
- Sets: PP (both LJs prompt), PD (LJ0 prompt, LJ1 displaced), DP (LJ0 displaced, LJ1 prompt), DD
  (both displaced: the signal plane). The VRs are PP, PD and DP at 150 <= m_LJLJ < 400 GeV.
- Working points of the limits (`systematics_study.WORKING_POINTS`). 2mu2e: isolated below 0.3,
  signal side |dphi| >= 2.6, control side below 2.4; a displaced muon-type LJ has at most 2 pixel
  hits; a displaced egamma-type LJ has at least 1 missing inner hit (the fewest over its electrons,
  where a photon counts as 999). 4mu: isolated below 0.3, |dphi| boundary 2.0, a displaced LJ has at
  most 3 pixel hits.

## Inputs, and what is read in data

The `abcd6d_2mu2e` and `abcd6d_4mu` histograms (`sidm/definitions/hists.py`, `abcd6d_hist`) of the
systematics study's campaigns: data `systematics_data_v2`, signal `systematics_v5`, simulated
background `systematics_v3`.

Data are read only in the regions of `iso_ratio_study.APPROVED`, all of them read before (the
record of each approval is in `APPROVALS`): A to D of the VRs and of the signal plane below 150 GeV,
and B to D of the signal plane above 150 GeV. This study slices them along the other axes of the
same histograms (`THIS_USE`). Before the data are opened, `01_safety_and_data.ipynb` judges each
region in simulation with the group's criteria at the finest binning read; all 38 are safe (the
largest signal is 0.83 events, in region C of the 2mu2e signal plane above 150 GeV). Region A of the
signal plane above 150 GeV is never read: `box_index` refuses any box that overlaps it.

## How to run

With the analysis environment of the top-level `README.md`, from this folder, in order:

    python3 -m jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=python3 <notebook>

1. `01_safety_and_data.ipynb` (about 4 minutes): the simulation, the safety check, and the data
   read, which happens only if every region is safe. Writes `safety.json` and `data_boxes.json`.
2. `02_isolation_ratio.ipynb` (under a minute): the tests in data. Writes `numbers_data.json`.
3. `03_simulation.ipynb` (about 1 minute): the simulated background. Writes `numbers_sim.json`.

The JSON files go to
`root://cmseos.fnal.gov//store/user/scampbel/sidm_coffea_outputs/iso_ratio_results/`. The figures
(`slides/figures`) and the tables and numbers of the deck (`slides/fragments`) are written by the
notebooks and are not committed. To build the deck: `cd slides && pdflatex iso_ratio.tex` (twice).
Every number in the deck is a macro written by the notebooks; a missing one shows as `??key`.

## Results

1. In 2mu2e the displaced egamma-type LJs are almost all photon-only LJs. 89% of PD's events have
   no electron with fewer than four missing inner hits, and the number of events per missing-hit
   value falls from 101 (one or two missing hits) to 30 (three), on the signal side. Every prompt
   egamma-type LJ (PP) holds an electron with no missing inner hit. PP and PD therefore differ in
   the kind of egamma-type LJ.
2. LJ0's isolation ratio rises with that kind: 0.64 next to an electron with no missing hit (PP),
   1.56 +- 0.23 times that next to an electron with one or two missing hits, and 2.02 +- 0.13 times
   next to a photon-only LJ.
3. No other variable of the histograms explains PD over PP. In bins of m_LJLJ, of LJ1's isolation,
   of |dphi| and of LJ0's pixel hits it stays between 1.26 and 2.57, and the Mantel-Haenszel common
   ratios are 1.85 to 1.95.
4. LJ0's own displacement does not change its ratio in either channel: DP over PP is 0.99 +- 0.20
   in 2mu2e and 0.95 +- 0.20 in 4mu.
5. In 4mu the displacement is a pixel-hit count of muons on both legs (71% of PD's displaced LJ1s
   have three pixel hits), so the PP/PD split does not change the kind of LJ. PD over PP is
   1.37 +- 0.30, 1.4 sigma above one and 1.6 sigma below 2mu2e's; the test had 84% power for a
   factor as large as 2mu2e's. In the closure region (DD below 150 GeV), 4mu (0.72 +- 0.18) lies
   3.9 sigma below 2mu2e (2.92 +- 0.75).
6. A possible explanation of the 2mu2e correlation, which these histograms cannot test, is the
   flavour of the event: in heavy-flavour pairs, semileptonic b and c decays give a non-isolated
   muon pair and an electron with no missing hit, while photon-only LJs come more often with
   processes in which the muon pair is isolated. One set does not follow the pattern: the control
   side of the 2mu2e signal plane above 150 GeV, 0.91 +- 0.29 of PP and 1.7 sigma below PD's control
   side.
7. In 2mu2e the ratio falls with m_LJLJ only on the signal side of |dphi|: in PP from 0.71 to 0.45
   (Cochran-Armitage trend p 0.0015) and in PD from 1.46 to 0.96 (p 5e-4). It is flat on the control
   side, in DP and in 4mu, and PD over PP is about the same in every bin (2.05, 1.72, 2.13). The fall
   comes from a growing share of the least isolated LJ0 (isolation 0.5 or more: 39% to 53% in PP),
   and it is present within the bins of LJ1's isolation and next to photon-only LJs. The histograms
   have no LJ pT axis, so a dependence on the LJ pT cannot be told apart from one on m_LJLJ.
8. The simulated background cannot test any of this. Its ratios are about half the data's, from 9
   to 38 effective events (PD over PP 1.24 +- 0.66), and there are no gamma+jets or V+gamma samples.
   In simulation PD is mostly QCD multijet, and 93% of its egamma-type LJs are in the last
   missing-hit bin, as in data.

## Possible next steps

A campaign over simulation, which needs no approval, with one new histogram that has the axes of
`abcd6d` (coarser where needed) and four more: the content of the egamma-type LJ (photons only,
electrons only, or both), the b-tagging score of the AK4 jet matched to each LJ (the jet that
enters the isolation), the pT of both LJs, and in simulation the hadron flavour of those jets. The
first tests whether the PD ratio belongs to the photon-only LJs, the b-tagging score and the flavour
test the flavour explanation, and the pT tests whether the fall follows the LJ pT or m_LJLJ. The
same histogram in data, for the VRs only, would be a new data campaign that needs the group's
approval; it should add every axis the study may need at once.
