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
background `systematics_v3`. In simulation only, also the `iso_ratio_*` histograms of the study's
own campaign `iso_ratio_v1` (below).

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
4. `04_campaign.ipynb` (under a minute): the study's simulation campaign (below), read from the
   merged outputs of `iso_ratio_v1` on EOS. Writes `numbers_campaign.json`.

The JSON files go to
`root://cmseos.fnal.gov//store/user/scampbel/sidm_coffea_outputs/iso_ratio_results/`. The figures
(`slides/figures`) and the tables and numbers of the decks (`slides/fragments`) are written by the
notebooks and are not committed. There are two decks:

- `slides/iso_ratio.tex`: the deck reviewed on 2026-12-14 (notebooks 01 to 03).
- `slides/iso_ratio_update.tex`: the update that followed the review, with the comparison with the
  October split, the sources of the muon pair and the simulation campaign (notebooks 02 to 04).

To build one: `cd slides && pdflatex <deck>.tex` (twice). Every number in the decks is a macro
written by the notebooks; a missing one shows as `??key`.

## Results

1. In 2mu2e the displaced egamma-type LJs are almost all photon-only LJs. 89% of PD's events have
   no electron with fewer than four missing inner hits. The study of the ABCD transfer factors in
   October (`sidm/studies/abcd_transfer` on the branch `abcd-transfer-demo`), whose histograms keep
   the photon-only LJs in a bin of their own, measured 88% photon-only LJs in its PD (86-90% per
   region, at m_LJLJ >= 150 GeV and its isolation cuts). Every prompt egamma-type LJ (PP) holds an
   electron with no missing inner hit. PP and PD therefore differ in the kind of egamma-type LJ.
2. LJ0's isolation ratio rises with that kind: 0.64 next to an electron with no missing hit (PP),
   1.56 +- 0.23 times that next to an electron with one or two missing hits, and 2.02 +- 0.13 times
   next to a photon-only LJ. Compared like for like with the October split (notebook 02, section
   2b), the two studies agree next to isolated egamma-type LJs (isolation below 0.25): x1.84 +- 0.34
   here and x1.55-1.72 in October for electrons with missing hits, x2.33 +- 0.19 and x2.35 for
   photon-only LJs. In both, the factors shrink as the egamma-type LJ becomes less isolated (here
   x1.22 +- 0.30 and x1.57 +- 0.18 at 0.25-0.5). October's electron classes reach PP's ratio
   (x0.98 +- 0.14) only next to egamma-type LJs with isolation 0.5 or more, which the regions of the
   limits do not hold.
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
6. A possible explanation of the 2mu2e correlation is the flavour of the event: PP would hold more
   heavy-flavour pairs, with a non-isolated muon pair in one jet and an electron with no missing
   hit from a semileptonic decay in the other, while photon-only LJs would come more often with an
   isolated muon pair. A muon-type LJ holds at least two muons (`muon_n >= 2` in `objects.py`) and a
   semileptonic b or c decay gives one, so a non-isolated pair needs a b -> c cascade with both
   decays semileptonic, a gluon splitting to a b or c pair inside one jet with a semileptonic decay
   of each hadron, a meson decaying to two muons inside a jet (J/psi from b-hadron decays; eta, rho,
   omega and phi in light-flavour jets), or pions and kaons that decay in flight or reach the muon
   system. An isolated pair needs a gamma* or Z with no jet around it, for instance a low-mass
   gamma* recoiling against a photon (V+gamma), which also gives a photon-only LJ. One set does not
   follow the pattern: the control side of the 2mu2e signal plane above 150 GeV, 0.91 +- 0.29 of PP
   and 1.7 sigma below PD's control side.
7. In 2mu2e the ratio falls with m_LJLJ only on the signal side of |dphi|: in PP from 0.71 to 0.45
   (Cochran-Armitage trend p 0.0015) and in PD from 1.46 to 0.96 (p 5e-4). It is flat on the control
   side, in DP and in 4mu, and PD over PP is about the same in every bin (2.05, 1.72, 2.13). The fall
   comes from a growing share of the least isolated LJ0 (isolation 0.5 or more: 39% to 53% in PP),
   and it is present within the bins of LJ1's isolation and next to photon-only LJs. These
   histograms have no LJ pT axis. The campaign's histograms have one, but in simulation region A
   holds at most 7 effective events in any bin of LJ0 pT and m_LJLJ, so a dependence on the LJ pT
   cannot yet be told apart from one on m_LJLJ.
8. The simulated background cannot test any of this. Its ratios are about half the data's, from 9
   to 38 effective events (PD over PP 1.24 +- 0.66), and there are no gamma+jets or V+gamma samples.
   In simulation PD is mostly QCD multijet, and 93% of its egamma-type LJs are in the last
   missing-hit bin, as in data.
9. The study's simulation campaign (below) names the source of the non-isolated muon pairs: b jets,
   with both muons from b or c decays. The ratio is larger in light-flavour jets than in b jets, and
   PD's region B holds fewer b jets than PP's. This is the direction the data show, but the
   simulation cannot test the size.

## The study's simulation campaign

`condor/campaign_configs/iso_ratio_v1.yaml` runs the collection `iso_ratio`
(`sidm/configs/hist_collections.yaml`) over the simulated background of `systematics_v3` without
the DYJetsToMuMu samples (their events are in DYJetsToLL) and over the signal points, with the
corrections of `systematics_v3`. Its four histograms (`sidm/definitions/hists.py`, `iso_ratio_*`)
have the region axes of `abcd6d` (`abcd_axes`), with LJ1's displacement axis keeping the
photon-only LJs (999 missing hits) in a bin of their own, and one question more each:

- `iso_ratio_lj1_origin_*`: the origin of LJ1, from NanoAOD's `genPartFlav` of its leading
  electron or photon (2mu2e) or of its two leading PF muons (4mu);
- `iso_ratio_lj0_origin_*`: the origin of LJ0's two leading PF muons, and LJ0's mass in windows
  around the eta, the rho and omega, the phi and the J/psi;
- `iso_ratio_btag_*`: the DeepJet b score of the jet matched to LJ0 (the jet of its isolation) at
  the 2018 working points, and the jet's hadron flavour;
- `iso_ratio_pt_*`: the pT of both LJs.

The generator axes hold -1 where there is no generator information. `iso_ratio_study.read_campaign`
reads the merged outputs (simulation only) into boxes that keep the extra axes.

### What the campaign shows

The campaign ran 2121 jobs and its regions hold the same simulated events as `systematics_v3`:
notebook 03's yields and effective events are reproduced exactly. In 2mu2e at
150 <= m_LJLJ < 400 GeV (notebook 04):

- PD's egamma-type LJ. 92% of PD's events have a photon-only LJ, as in data (89% in the last
  missing-hit bin) and in October (88%). Half of the photon-only LJs hold a prompt photon (radiated
  in multijet events, since there are no gamma+jets or V+gamma samples) and half an unmatched or
  non-prompt photon (as from pi0 decays). The electrons with one or two missing hits are mostly
  conversions of prompt photons (52%). PP's electron with no missing hit is unmatched in 49% of the
  events, comes from a b or c decay in 24% and is prompt in 19%. LJ0's ratio is 0.44 +- 0.17 next to
  a photon-only LJ and 0.34 +- 0.12 in PP.
- LJ0's muon pair. In the non-isolated region B, both muons come from b or c decays in 73% (PP) and
  62% (PD) of the events; the matched jet has hadron flavour b in 90% and 78% and passes the medium
  DeepJet working point in 83% and 68%. In the isolated region A the pairs are more often prompt
  (38% in PP) or from light hadrons (43% in PD). In PP's region B, LJ0's mass lies between the phi
  and the J/psi (1.15 to 2.8 GeV) in 61% of the events and in the J/psi window in 9%: mostly a
  b -> c cascade or two heavy-flavour hadrons in one jet, rarely a resonance.
- The ratio by jet flavour: 0.21 +- 0.10 (PP) and 0.31 +- 0.17 (PD) in b jets, 1.80 +- 1.47 and
  1.20 +- 0.89 in light-flavour jets. PD's region B holds fewer b jets (78% against 90%), which
  raises its ratio. The simulated PD over PP (1.24 +- 0.66) cannot say how much of the data's
  factor of two this explains, and PP's electron comes from a b or c decay in only 24% of the
  events, where the flavour picture has it come from the other b.
- The LJ pT: region A holds at most 7 effective events in any bin of LJ0 pT and m_LJLJ.
- 4mu: the non-isolated leading LJs are b jets too (94% in PP, 72% in PD), mostly with LJ0's mass
  in the J/psi window, but from 3 and 5 effective events. Many 4mu LJs hold fewer than two PF muons
  (73% of PD's isolated LJ0s, 79% of PD's displaced LJ1s), whose origin these histograms do not
  give.

## Possible next steps

- A V+gamma sample with a low dilepton-mass threshold, to test whether the isolated muon pairs next
  to photon-only LJs come from a low-mass gamma* recoiling against a real photon, which the
  simulated background lacks. `ZGToLLG_01J_5f_lowMLL_lowGPt_TuneCP5_13TeV-amcatnloFXFX-pythia8`
  exists for 2018 UL, but its AODSIM (78.8M events, 28 TB, and an extension of 80.7M events, 29 TB)
  is on tape only, and the LLP NanoAOD needs AODSIM for the displaced standalone muons: it needs a
  tape recall and the two production steps (LLP MiniAOD, then LLP NanoAOD). A decision for the
  group.
- The `iso_ratio_*` histograms in data, for the regions read here, would measure the content of PD
  at the working point of the limits, how often LJ0's jet is b-tagged in PP's and PD's regions A
  and B, and the ratio in bins of the LJ pT within the m_LJLJ bins, where the factor of two and the
  fall with m_LJLJ are seen. The origin and the hadron flavour exist only in simulation. The
  regions would first be judged again in simulation at the binning of the new axes. That is a new
  data campaign and needs the group's approval; it should add every axis the study may need at
  once.
