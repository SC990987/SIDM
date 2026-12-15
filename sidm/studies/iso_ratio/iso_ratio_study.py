"""Helpers shared by the notebooks of the isolation-ratio study (sidm/studies/iso_ratio)

The question: in the 2mu2e validation regions of the isolation-displacement ABCD plane, the
ratio of isolated to non-isolated muon-type lepton jets is higher when the egamma-type lepton
jet is displaced (PD) than when both are prompt (PP), and it falls with m_LJLJ in PP and PD;
why, and why the 4mu regions do not show the same. Every number comes from the abcd6d_*
histograms of the systematics study's campaigns (sidm/definitions/hists.py, abcd6d_hist). Their
axes are the isolations of the two lepton jets of the analysis pair (iso0: the muon-type one,
the leading one in 4mu; iso1: the other one), their displacement variables (disp0: the most
pixel hits of a muon of LJ0; disp1: in 2mu2e the fewest missing inner hits of an electron or
photon of the egamma-type LJ, a photon counting as 999, in 4mu the pixel hits of LJ1), |dphi|
between the two, and m_LJLJ.

The sets of each channel, at its working point (systematics_study.WORKING_POINTS): PP (both
lepton jets prompt), PD (LJ0 prompt, LJ1 displaced), DP (LJ0 displaced, LJ1 prompt) and DD (both
displaced: the signal plane). In each set, regions A to D of the isolation-|dphi| plane: A and B
hold LJ0 isolated (0 <= iso0 < 0.3) or not on the signal side of |dphi|, C and D the same on the
control side. The isolation ratio of a set is A/B (or C/D on the control side), the odds of LJ0
being isolated; the ratio of two sets' isolation ratios is an odds ratio.

Data are read only in the regions of APPROVED, after the safety check in simulation of every one
of them at the binning read (safety_rows, require_safe). Region A of DD at m_LJLJ >= 150 GeV is
the signal region: it is never read in data, and box_index refuses any box that overlaps it.
"""

import json
import math
import os
import sys
from dataclasses import dataclass

import fsspec
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from scipy import stats

from sidm import BASE_DIR
from sidm.studies.systematics import systematics_study as ss

LIMIT_PLOTTING = os.path.join(BASE_DIR, "studies", "limit_plotting")
if LIMIT_PLOTTING not in sys.path:
    sys.path.insert(0, LIMIT_PLOTTING)
# pylint: disable=wrong-import-position,wrong-import-order,import-error
import datacard_tools as dt  # noqa: E402
import plot_tools as pt  # noqa: E402
# pylint: enable=wrong-import-position,wrong-import-order,import-error

# --- inputs --------------------------------------------------------------------------------------
EOS = "/store/user/scampbel/sidm_coffea_outputs"
DATA_DIR = f"{EOS}/systematics_data_v2"        # collision data, the abcd6d_* histograms
SIGNAL_DIR = f"{EOS}/systematics_v5"           # signal with every correction (the limits' signal)
BACKGROUND_DIR = f"{EOS}/systematics_v3"       # simulated background
RESULTS_DIR = f"{EOS}/iso_ratio_results"       # what the notebooks write
CAMPAIGN = "systematics_v5"                    # datacard_tools.Campaign of these inputs
STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(STUDY_DIR, "slides", "figures")

CHANNELS = ("SR_2mu2e", "SR_4mu")
HISTS = {"SR_2mu2e": "abcd6d_2mu2e", "SR_4mu": "abcd6d_4mu"}
AXES = ("iso0", "iso1", "disp0", "disp1", "abs_dphi", "ljlj_mass")
LABELS = {"SR_2mu2e": r"$2\mu2e$", "SR_4mu": r"$4\mu$"}

# the sets: the state of LJ0 and of LJ1
SETS = {"PP": ("prompt", "prompt"), "PD": ("prompt", "displaced"),
        "DP": ("displaced", "prompt"), "DD": ("displaced", "displaced")}
SET_LEGS = {"SR_2mu2e": {"PP": "both prompt", "PD": "muon-type prompt, egamma-type displaced",
                         "DP": "muon-type displaced, egamma-type prompt", "DD": "both displaced"},
            "SR_4mu": {"PP": "both prompt", "PD": "leading prompt, subleading displaced",
                       "DP": "leading displaced, subleading prompt", "DD": "both displaced"}}
# m_LJLJ windows (GeV): the validation regions, below 150 GeV, and the signal plane's range
WINDOWS = {"VR": (150.0, 400.0), "low": (0.0, 150.0), "high": (150.0, math.inf)}
# region: (LJ0 isolated, signal side of |dphi|)
REGIONS = {"A": (True, True), "B": (False, True), "C": (True, False), "D": (False, False)}

# The data regions this study reads, (channel, set, window, region), with what each was approved
# as. The VRs and the low-mass signal plane were read in the tests of the isolation-displacement
# plane (sidm/studies/vr_abcd_4mu, history of systematicsStudy), the signal plane's B, C and D for
# the limits (sidm/studies/systematics). This study reads the same regions again, sliced along the
# other axes of the same histograms (the user, 2026-12-14, after the group asked why the isolation
# ratio of the 2mu2e validation regions is not flat).
APPROVED = tuple(
    [(ch, s, "VR", r) for ch in CHANNELS for s in ("PP", "PD", "DP") for r in "ABCD"]
    + [(ch, "DD", "low", r) for ch in CHANNELS for r in "ABCD"]
    + [(ch, "DD", "high", r) for ch in CHANNELS for r in "BCD"])
APPROVALS = {
    ("SR_2mu2e", "VR"): "2026-11-04, the user: A to D of the 2mu2e validation regions PP and PD "
                        "(150-600 GeV) and DP (150-400 GeV); read at 150-400 GeV for the tests of "
                        "the isolation-displacement plane (2026-11-25)",
    ("SR_4mu", "VR"): "2026-11-21, the user: A to D of PP, PD and DP at 150 <= m_LJLJ < 400 GeV, "
                      "at most 3 pixel hits on a displaced LJ, |dphi| boundary 2.0; read again for "
                      "the tests of the isolation-displacement plane (2026-11-24)",
    ("SR_2mu2e", "low"): "2026-11-25, the user: \"go ahead with the 2mu2e closure test\": A to D of "
                         "the signal plane below 150 GeV at the working point",
    ("SR_4mu", "low"): "2026-11-25, the user: proceed as the slides describe (the advisor: the "
                       "both-displaced region below 150 GeV is safe to unblind): A to D of the "
                       "signal plane below 150 GeV",
    ("SR_2mu2e", "high"): "2026-11-16, the advisor via the user: regions B, C and D of the signal "
                          "plane, m_LJLJ included; region A never read",
    ("SR_4mu", "high"): "2026-11-16, the advisor via the user: regions B, C and D of the signal "
                        "plane, m_LJLJ included; region A never read",
}
THIS_USE = ("2026-12-14, the user: investigate why the isolation ratio of the 2mu2e validation "
            "regions is not flat (the regions above, sliced along the other axes of the "
            "abcd6d_* histograms)")


class BlindingError(RuntimeError):
    """A data step asked for something it may not read"""


# --- bins of the abcd6d_* axes --------------------------------------------------------------------
def flow_bins(axis, lo=-math.inf, hi=math.inf):
    """Flow indices (the h.view(flow=True) layout) of the bins of a Variable axis inside [lo, hi):
    the underflow when lo is -inf, the overflow when hi is inf. lo and hi must be bin edges, so
    that every region is a sum of whole bins."""
    edges = np.asarray(axis.edges)

    def edge(value):
        i = int(np.argmin(np.abs(edges - value)))
        if abs(edges[i] - value) > 1e-9:
            raise ValueError(f"{value} is not a bin edge of {axis.name}: {edges}")
        return i

    first = 0 if lo == -math.inf else edge(lo) + 1
    stop = len(edges) + 1 if hi == math.inf else edge(hi) + 1
    return list(range(first, stop))


def bin_range(axis, index):
    """(lo, hi) of the bin at a flow index, -inf and inf for the flow bins"""
    edges = np.asarray(axis.edges)
    lo = -math.inf if index == 0 else float(edges[index - 1])
    hi = math.inf if index == len(edges) else float(edges[index])
    return lo, hi


def leg_bins(axis, channel, leg, state):
    """Flow indices of a displacement axis for one lepton jet (leg 0 or 1) prompt or displaced,
    as shape_tools.Selection cuts it and inverts it: at most pixel_hit_max - 0.5 pixel hits is
    displaced, and in 2mu2e at least one missing hit (a photon-only LJ included) for LJ1"""
    wp = ss.WORKING_POINTS[channel]
    if leg == 1 and channel == "SR_2mu2e":
        cut = wp.lost_hit_min
        return flow_bins(axis, cut) if state == "displaced" else flow_bins(axis, hi=cut)
    cut = wp.pixel_hit_max
    return flow_bins(axis, hi=cut) if state == "displaced" else flow_bins(axis, cut)


def box_index(axes, channel, set_, window, region, simulation=False):
    """{axis: flow indices} of one region of one set in one m_LJLJ window, at the channel's working
    point. For data (simulation False) only the boxes of APPROVED, and never one that overlaps
    region A of the signal plane at m_LJLJ >= 150 GeV."""
    if not simulation and (channel, set_, window, region) not in APPROVED:
        raise BlindingError(f"{channel} {set_} {window} {region}: not an approved data region")
    ax = {a.name: a for a in axes}
    wp = ss.WORKING_POINTS[channel]
    isolated, signal_side = REGIONS[region]
    floor = 0.0 if wp.iso_floor is None else wp.iso_floor
    lo, hi = WINDOWS[window]
    index = {
        "iso0": (flow_bins(ax["iso0"], floor, wp.iso_cut) if isolated
                 else flow_bins(ax["iso0"], wp.iso_cut)),
        "iso1": flow_bins(ax["iso1"], floor, wp.iso_other),
        "disp0": leg_bins(ax["disp0"], channel, 0, SETS[set_][0]),
        "disp1": leg_bins(ax["disp1"], channel, 1, SETS[set_][1]),
        "abs_dphi": (flow_bins(ax["abs_dphi"], wp.dphi_cut) if signal_side
                     else flow_bins(ax["abs_dphi"], hi=wp.dphi_control)),
        "ljlj_mass": flow_bins(ax["ljlj_mass"], lo, hi),
    }
    if not simulation:
        signal_region = {
            "iso0": flow_bins(ax["iso0"], floor, wp.iso_cut),
            "disp0": leg_bins(ax["disp0"], channel, 0, "displaced"),
            "disp1": leg_bins(ax["disp1"], channel, 1, "displaced"),
            "abs_dphi": flow_bins(ax["abs_dphi"], wp.dphi_cut),
            "ljlj_mass": flow_bins(ax["ljlj_mass"], WINDOWS["high"][0]),
        }
        if all(set(index[a]) & set(bins) for a, bins in signal_region.items()):
            raise BlindingError(f"{channel} {set_} {window} {region} overlaps region A of the "
                                "signal plane at m_LJLJ >= 150 GeV")
    return index


@dataclass
class Box:
    """The bins of one region (sumw and sumw2 over the axes names, the AXES unless the histogram
    has more, restricted to the region's bins) and the (lo, hi) of each kept bin per axis"""

    sumw: np.ndarray
    sumw2: np.ndarray
    bins: dict
    names: tuple = AXES

    def __add__(self, other):
        if other.bins != self.bins or other.names != self.names:
            raise ValueError("boxes with different bins")
        return Box(self.sumw + other.sumw, self.sumw2 + other.sumw2, self.bins, self.names)

    def project(self, keep=(), **where):
        """(sumw, sumw2) summed over every axis but those of keep (in that order), after
        restricting axes to the bins inside where[axis] = (lo, hi)"""
        w, w2 = self.sumw, self.sumw2
        for name, (lo, hi) in where.items():
            k = self.names.index(name)
            take = [i for i, (a, b) in enumerate(self.bins[name]) if a >= lo and b <= hi]
            w, w2 = np.take(w, take, axis=k), np.take(w2, take, axis=k)
        other = tuple(i for i, name in enumerate(self.names) if name not in keep)
        w, w2 = w.sum(axis=other), w2.sum(axis=other)
        kept = [name for name in self.names if name in keep]
        order = [kept.index(name) for name in keep]
        return np.transpose(w, order), np.transpose(w2, order)

    def to_dict(self):
        """JSON-able form"""
        return {"bins": {a: [list(b) for b in v] for a, v in self.bins.items()},
                "sumw": self.sumw.tolist(), "sumw2": self.sumw2.tolist(),
                "names": list(self.names)}

    @classmethod
    def from_dict(cls, d):
        """Inverse of to_dict (the payloads written before the names were kept hold the AXES)"""
        return cls(np.asarray(d["sumw"], dtype=float), np.asarray(d["sumw2"], dtype=float),
                   {a: [tuple(b) for b in v] for a, v in d["bins"].items()},
                   tuple(d.get("names", AXES)))


def channel_arrays(h, channel, syst="nominal"):
    """(sumw, sumw2) of one channel (and one weight category, if h has a syst axis) of an abcd6d_*
    or iso_ratio_* histogram in the flow layout, over its other axes, which start with the AXES"""
    value = dt.CAMPAIGNS[CAMPAIGN].channels[channel].selection
    index = []
    for axis in h.axes:
        if axis.name == "channel":
            index.append(list(axis).index(value))
        elif axis.name == "syst":
            index.append(list(axis).index(syst))
        else:
            index.append(slice(None))
    names = [a.name for a in h.axes if a.name not in ("channel", "syst")]
    if tuple(names[:len(AXES)]) != AXES:
        raise ValueError(f"unexpected axes {names}")
    view = h.view(flow=True)
    return view["value"][tuple(index)], view["variance"][tuple(index)]


def extract(h, channel, keys, simulation, syst="nominal"):
    """{key: Box} of the boxes keys ((set, window, region) of one channel) of one histogram; the
    axes after the AXES (those of the iso_ratio_* histograms) are kept whole, flow bins included"""
    sumw, sumw2 = channel_arrays(h, channel, syst)
    axes = [a for a in h.axes if a.name not in ("channel", "syst")]
    names = tuple(a.name for a in axes)
    out = {}
    for key in keys:
        index = box_index(axes[:len(AXES)], channel, *key, simulation=simulation)
        index.update({a.name: list(range(len(a.edges) + 1)) for a in axes[len(AXES):]})
        grid = np.ix_(*[index[a] for a in names])
        bins = {a.name: [bin_range(a, i) for i in index[a.name]] for a in axes}
        out[(channel,) + key] = Box(np.array(sumw[grid]), np.array(sumw2[grid]), bins, names)
    return out


# --- simulation and the safety check ------------------------------------------------------------
SIMULATION_ONLY = tuple((ch, "DD", "high", "A") for ch in CHANNELS)   # region A, simulation only


def read_simulation(signal_dir=SIGNAL_DIR, background_dir=BACKGROUND_DIR):
    """{"background": {sample: {key: Box}}, "signal": {point: {key: Box}}} of every box of APPROVED
    and region A of the signal plane, nominal weights, the signal at the 1 fb reference
    (datacard_tools.read_coffea). The DYJetsToMuMu samples are left out (their events are in
    DYJetsToLL). signal_dir None reads the background only. Stops at a data sample."""
    out = {"background": {}, "signal": {}}
    keys = {ch: [k[1:] for k in APPROVED + SIMULATION_ONLY if k[0] == ch] for ch in CHANNELS}
    for directory in (d for d in (signal_dir, background_dir) if d):
        for url in ss.list_coffea(directory):
            for sample, sample_out in dt.read_coffea(url).items():
                if not dt.is_simulation(sample, sample_out):
                    raise BlindingError(f"{url}: {sample} is data")
                is_signal = dt.parse_signal_name(sample) is not None
                if is_signal != (directory == signal_dir):
                    continue
                if sample in ss.EXCLUDED_BACKGROUNDS:
                    continue
                boxes = {}
                for ch in CHANNELS:
                    boxes.update(extract(sample_out["hists"][HISTS[ch]], ch, keys[ch], True))
                out["signal" if is_signal else "background"][sample] = boxes
    return out


def grid_points(sim, xs):
    """The 96 points of the limit grid: both final states, a model cross section, L_xy >= 3 cm"""
    points = sorted(p for p in sim["signal"] if p in xs and pt.parse_point(p)["lxy"] >= 3.0)
    if len(points) != 96:
        raise ValueError(f"{len(points)} grid points, not 96")
    return points


def safety_rows(sim, xs=None):
    """The group's criteria (systematics_study.safety_row) for every data box of APPROVED, over its
    finest bins (every kept bin of every axis, the binning this study reads), worst case over the
    96 grid points at their model cross sections, with the stress test; and per channel the union
    of the boxes that are safe only through the S < 1 rule"""
    xs = xs or pt.theory_xs_fb()
    points = grid_points(sim, xs)
    rows = []
    for ch in CHANNELS:
        by_events = []
        for key in [k for k in APPROVED if k[0] == ch]:
            background = {s: (b[key].sumw.ravel(), b[key].sumw2.ravel())
                          for s, b in sim["background"].items()}
            signal = {p: sim["signal"][p][key].sumw.ravel() * xs[p] for p in points}
            row = {"control sample": " ".join(key[:3]), **ss.safety_row(key[3], background, signal)}
            rows.append(row)
            if ss.passes(row) and "events" in (row["counting branch"], row["shape branch"]):
                by_events.append(key)
        if len(by_events) > 1:
            background = {s: tuple(np.concatenate([getattr(b[k], f).ravel() for k in by_events])
                                   for f in ("sumw", "sumw2"))
                          for s, b in sim["background"].items()}
            signal = {p: np.concatenate([sim["signal"][p][k].sumw.ravel() for k in by_events])
                      * xs[p] for p in points}
            rows.append({"control sample": f"{ch} union",
                         **ss.safety_row("the regions safe through S < 1", background, signal)})
    return rows


def require_safe(rows):
    """Stop unless every data box of APPROVED and every union row is safe: the data step calls
    this before it opens anything derived from data"""
    judged = {(r["control sample"], r["region"]): r for r in rows}
    refused = [k for k in APPROVED
               if not ss.passes(judged.get((" ".join(k[:3]), k[3]), {k: "?" for k in ss.VERDICT_KEYS
                                                                      + ss.SPARSE_VERDICT_KEYS}))]
    refused += [(r["control sample"], r["region"]) for r in rows
                if r["control sample"].endswith("union") and not ss.passes(r)]
    if refused:
        raise BlindingError(f"not safe to read in data: {refused}")


def safety_table(rows):
    """The safety rows as text lines (region, B and its effective events, worst S, S/(S+B), Z,
    binned Z, verdicts)"""
    lines = [f"{'set':24s} {'region':32s} {'B':>9s} {'(eff.)':>7s} {'worst S':>9s} "
             f"{'S/(S+B)':>8s} {'Z':>5s} {'Zbin':>5s}  verdicts"]
    for r in rows:
        verdicts = ", ".join(sorted({r[k] for k in ss.VERDICT_KEYS + ss.SPARSE_VERDICT_KEYS}))
        lines.append(f"{r['control sample']:24s} {r['region']:32s} {r['B']:9.3g} {r['neff']:7.1f} "
                     f"{r['S']:9.3g} {100 * r['contam']:7.2f}% {r['z']:5.2f} "
                     f"{r['z_binned_all']:5.2f}  {verdicts}")
    return lines


# --- data ----------------------------------------------------------------------------------------
def read_data(rows, directory=DATA_DIR):
    """{key: Box} of every data box of APPROVED, summed over the data samples of directory, after
    require_safe(rows). Region A of the signal plane at m_LJLJ >= 150 GeV is never extracted
    (box_index refuses it)."""
    require_safe(rows)
    keys = {ch: [k[1:] for k in APPROVED if k[0] == ch] for ch in CHANNELS}
    files = ss.list_coffea(directory)
    if not files:
        raise FileNotFoundError(f"no .coffea files in {directory}")
    total = {}
    for url in files:
        for sample, sample_out in dt.read_coffea(url).items():
            if dt.is_simulation(sample, sample_out):
                raise ValueError(f"{url}: {sample} is simulation, not data")
            for ch in CHANNELS:
                for key, box in extract(sample_out["hists"][HISTS[ch]], ch, keys[ch], False).items():
                    total[key] = total[key] + box if key in total else box
    for key, box in total.items():
        if not np.allclose(box.sumw, box.sumw2):
            raise ValueError(f"{key}: data with non-unit weights")
    return total


def data_payload(boxes, rows):
    """The data read as JSON: what was approved, this use, the inputs, and the boxes"""
    return {"approved": {f"{ch} {w}": text for (ch, w), text in APPROVALS.items()},
            "this use": THIS_USE, "data": DATA_DIR, "signal": SIGNAL_DIR,
            "background": BACKGROUND_DIR, "safety": {f"{r['control sample']} {r['region']}":
                                                     ss.passes(r) for r in rows},
            "boxes": {" ".join(k): b.to_dict() for k, b in boxes.items()}}


def boxes_from_payload(payload):
    """Inverse of data_payload; stops if the payload holds region A of the signal plane"""
    out = {}
    for name, d in payload["boxes"].items():
        key = tuple(name.split())
        if key not in APPROVED:
            raise BlindingError(f"{name}: not an approved data region")
        out[key] = Box.from_dict(d)
    return out


def write_json(obj, name, directory=RESULTS_DIR):
    """Write obj as JSON to directory on EOS (xrootd) and make it readable"""
    url = ss.eos_url(f"{directory}/{name}")
    fs, path = fsspec.core.url_to_fs(url)
    fs.mkdir(os.path.dirname(path), create_parents=True, exist_ok=True)
    with fs.open(path, "wb") as handle:
        handle.write(json.dumps(obj, indent=1, default=float).encode())
    fs.chmod(path, 0o644)
    return url


def read_json(name, directory=RESULTS_DIR):
    """A JSON file of directory on EOS"""
    with fsspec.open(ss.eos_url(f"{directory}/{name}"), "rt") as handle:
        return json.load(handle)


# --- counting -----------------------------------------------------------------------------------
def iso_non(boxes, channel, set_, window, side="signal", keep=(), **where):
    """(isolated, non-isolated) sumw of a set on one side of |dphi| (signal: regions A and B;
    control: C and D), summed over every axis but keep"""
    iso, non = ("A", "B") if side == "signal" else ("C", "D")
    return (boxes[(channel, set_, window, iso)].project(keep, **where)[0],
            boxes[(channel, set_, window, non)].project(keep, **where)[0])


def odds(iso, non):
    """The isolation ratio iso/non and its 68% interval (lo, hi), from the Clopper-Pearson
    interval of the isolated fraction iso/(iso + non)"""
    iso, non = float(iso), float(non)
    n = iso + non
    if n == 0:
        return math.nan, math.nan, math.nan
    lo_f = stats.beta.ppf(0.15865, iso, non + 1) if iso > 0 else 0.0
    hi_f = stats.beta.ppf(1 - 0.15865, iso + 1, non) if non > 0 else 1.0

    def to_odds(fraction):
        """The odds of a fraction"""
        return fraction / (1 - fraction) if fraction < 1 else math.inf

    return iso / non if non > 0 else math.inf, to_odds(lo_f), to_odds(hi_f)


def odds_error(iso, non):
    """Symmetric 1 sigma of the isolation ratio, r sqrt(1/iso + 1/non) (the convention of the
    earlier decks)"""
    r = iso / non
    return r * math.sqrt(1 / iso + 1 / non)


def odds_ratio(a, b, c, d):
    """(a/b)/(c/d) of the 2x2 table, its 1 sigma from the variance of its log (1/a + 1/b + 1/c +
    1/d), and the two-sided Fisher exact p"""
    r = (a / b) / (c / d)
    sigma = r * math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    p = stats.fisher_exact([[round(a), round(b)], [round(c), round(d)]])[1]
    return r, sigma, p


def mantel_haenszel(tables):
    """Common odds ratio of 2x2 tables [(a, b, c, d), ...] (a/b against c/d in each stratum): the
    Mantel-Haenszel estimate, the Robins-Breslow-Greenland 1 sigma of its log, and the p of the
    Cochran-Mantel-Haenszel test of a common odds ratio of 1"""
    t = np.asarray([x for x in tables if sum(x) > 0 and (x[0] + x[1]) > 0 and (x[2] + x[3]) > 0],
                   dtype=float)
    a, b, c, d = t.T
    n = a + b + c + d
    num, den = a * d / n, b * c / n
    r = num.sum() / den.sum()
    p_ = (a + d) / n
    q_ = (b + c) / n
    var = ((p_ * num).sum() / (2 * num.sum() ** 2)
           + ((p_ * den + q_ * num).sum()) / (2 * num.sum() * den.sum())
           + (q_ * den).sum() / (2 * den.sum() ** 2))
    # CMH statistic: sum over strata of a - E[a], against its hypergeometric variance
    row1, row2, col1, col2 = a + b, c + d, a + c, b + d
    expected = row1 * col1 / n
    variance = row1 * row2 * col1 * col2 / (n ** 2 * (n - 1))
    chi2 = (abs((a - expected).sum()) - 0.5) ** 2 / variance.sum()
    return r, math.sqrt(var), float(stats.chi2.sf(chi2, 1))


def homogeneity(iso, non, ntoys=20000, seed=1):
    """Test of one isolated fraction in every bin: the chi2 of the 2 x k table against the pooled
    fraction, and its p from toys that keep each bin's total and draw its isolated count from a
    binomial of the pooled fraction (exact enough for small counts)"""
    iso, non = np.asarray(iso, dtype=float), np.asarray(non, dtype=float)
    n = iso + non
    keep = n > 0
    iso, n = iso[keep], n[keep]
    f = iso.sum() / n.sum()

    def chi2(x):
        e1, e2 = n * f, n * (1 - f)
        return (((x - e1) ** 2 / e1) + (((n - x) - e2) ** 2 / e2)).sum(axis=-1)

    observed = float(chi2(iso))
    rng = np.random.default_rng(seed)
    toys = rng.binomial(n.astype(int), f, size=(ntoys, len(n)))
    return observed, len(n) - 1, float((chi2(toys) >= observed - 1e-9).mean())


def trend(iso, non, scores=None):
    """Cochran-Armitage test of a linear trend of the isolated fraction over ordered bins: the
    z statistic (negative when the fraction falls) and its two-sided p"""
    iso, non = np.asarray(iso, dtype=float), np.asarray(non, dtype=float)
    n = iso + non
    s = np.arange(len(n), dtype=float) if scores is None else np.asarray(scores, dtype=float)
    p = iso.sum() / n.sum()
    t = (s * (iso - n * p)).sum()
    var = p * (1 - p) * ((n * s ** 2).sum() - (n * s).sum() ** 2 / n.sum())
    z = t / math.sqrt(var)
    return z, float(2 * stats.norm.sf(abs(z)))


def compare_odds_ratios(r1, s1, r2, s2):
    """z (in sigma) and two-sided p of the difference of two independent odds ratios r1 +- s1 and
    r2 +- s2, on the log scale, where their errors are close to Gaussian"""
    z = (math.log(r1) - math.log(r2)) / math.hypot(s1 / r1, s2 / r2)
    return z, float(2 * stats.norm.sf(abs(z)))


def power(iso_ref, non_ref, n_test, factor, alpha=0.05, ntoys=20000, seed=1):
    """Probability that the exact test of a set against the reference (Fisher, two-sided) gives
    p < alpha if the set's isolation ratio were factor times the reference's: toys keep both
    totals and draw the isolated counts from binomials, the reference at its measured fraction"""
    n_ref, n_test = int(round(iso_ref + non_ref)), int(round(n_test))
    f_ref = iso_ref / n_ref
    odds_test = factor * f_ref / (1 - f_ref)
    rng = np.random.default_rng(seed)
    a = rng.binomial(n_test, odds_test / (1 + odds_test), ntoys)
    c = rng.binomial(n_ref, f_ref, ntoys)
    p = np.array([stats.fisher_exact([[x, n_test - x], [y, n_ref - y]])[1] for x, y in zip(a, c)])
    return float((p < alpha).mean())


def strata(boxes, channel, axis, test="PD", ref="PP"):
    """(bins, tables) of the test set's isolated and non-isolated counts against the reference's,
    [(a, b, c, d)], per bin of axis in the VRs: the signal side, and for abs_dphi the bins of both
    sides (the signal side has one). Bins without events are left out."""
    sides = ("control", "signal") if axis == "abs_dphi" else ("signal",)
    bins, tables = [], []
    for side in sides:
        region = "A" if side == "signal" else "C"
        if boxes[(channel, test, "VR", region)].bins[axis] != boxes[(channel, ref, "VR", region)].bins[axis]:
            raise ValueError(f"{test} and {ref} differ in the bins of {axis}")
        a, b = iso_non(boxes, channel, test, "VR", side, keep=(axis,))
        c, d = iso_non(boxes, channel, ref, "VR", side, keep=(axis,))
        for edges, cells in zip(boxes[(channel, test, "VR", region)].bins[axis], zip(a, b, c, d)):
            if sum(cells) > 0:
                bins.append(edges)
                tables.append(tuple(float(x) for x in cells))
    return bins, tables


def lj1_categories(boxes, channel, side="signal", **where):
    """[(label, set, isolated, non-isolated)] per category of LJ1's displacement variable in the
    VRs, from prompt to displaced: PP as one category, then PD per bin of disp1; where restricts
    other axes as in Box.project"""
    out = [(hit_label(*_span(boxes[(channel, "PP", "VR", "A")].bins["disp1"]), channel), "PP",
            *[float(x) for x in iso_non(boxes, channel, "PP", "VR", side, **where)])]
    iso, non = iso_non(boxes, channel, "PD", "VR", side, keep=("disp1",), **where)
    cats = list(zip(boxes[(channel, "PD", "VR", "A")].bins["disp1"], iso, non))
    if channel == "SR_4mu":
        cats = cats[::-1]    # fewer pixel hits is more displaced
    for (lo, hi), a, b in cats:
        if lo != -math.inf:  # the underflow (no hits value below -0.5 exists)
            out.append((hit_label(lo, hi, channel), "PD", float(a), float(b)))
    return out


def _span(bins):
    """(lo, hi) covered by consecutive bins, without the underflow"""
    finite = [b for b in bins if b[0] != -math.inf]
    return finite[0][0], finite[-1][1]


def hit_label(lo, hi, channel):
    """Text for a bin [lo, hi) of hits: '1-2', '3', '>= 4' ('or no electron' for the egamma-type
    LJ, where a photon counts as 999 missing hits)"""
    if hi == math.inf:
        return r"$\geq$" + f" {math.ceil(lo)}" + (" or\nno electron" if channel == "SR_2mu2e" else "")
    first, last = math.ceil(lo), math.floor(hi)
    return f"{first}" if first == last else f"{first}–{last}"


def bin_label(axis, lo, hi):
    """Text for a bin [lo, hi) of an abcd6d axis"""
    if axis in ("disp0", "disp1"):
        return hit_label(lo, hi, "")
    if axis == "abs_dphi":
        return f"< {hi:.1f}" if lo == 0 else (r"$\geq$" + f" {lo:.1f}" if hi > 3.1 else f"{lo:.1f}–{hi:.1f}")
    if lo == 0 and axis != "ljlj_mass":
        return f"< {hi:g}"
    return r"$\geq$" + f" {lo:g}" if hi == math.inf else f"{lo:g}–{hi:g}"


# The October split of PD by the class of the egamma-type LJ, from Dongyub Lee's inclusive 6D
# histograms, which keep the photon-only LJs (999 missing hits) in a bin of their own: the study
# of the ABCD transfer factors, sidm/studies/abcd_transfer on the branch abcd-transfer-demo of
# github.com/murtaza-safdari/SIDM at 94f2cce (2026-10-16). 2mu2e data, m_LJLJ >= 150 GeV, LJ1
# isolation below 0.5 for the analysis plane. Copied here so that the deck can cite them.
OCTOBER_SPLIT = {
    "source": "sidm/studies/abcd_transfer, branch abcd-transfer-demo of murtaza-safdari/SIDM, "
              "94f2cce (2026-10-16)",
    # plane_search.ipynb, section 2 (egm_class_table): events of PD per region, by the class of the
    # egamma-type LJ: one missing hit, 2 to 9, photon-only (the search plane's working point)
    "pd_classes": {"A": (81, 55, 1207), "B": (67, 58, 761), "C": (11, 13, 172),
                   "D": (11, 9, 143)},
    # transfer_factors.ipynb, section 6.2: the muon-type LJ's ratio (iso0 < 0.25 over iso0 >= 0.5)
    # at |dphi| >= 2.0 with the muon-type LJ prompt, next to prompt egamma-type LJs (PP), displaced
    # ones holding an electron, and photon-only ones; A/B among isolated egamma-type LJs (iso1 <
    # 0.25), C/D among non-isolated ones (iso1 >= 0.5)
    "ab": {"PP": "0.69", "electron": "1.07--1.19", "photon-only": "1.62"},
    "cd": {"PP": (1056, 1464), "electron": (84, 119), "photon-only": (399, 312)},
}


# --- simulated background: composition ----------------------------------------------------------
GROUPS = {"QCD multijet": ("QCD_",), "DY, 10-50 GeV": ("DYJetsToLL_M10to50",),
          "DY, above 50 GeV": ("DYJetsToLL_M50",), "ttbar": ("TTJets",),
          "diboson": ("WW", "WZ", "ZZ")}


def background_group(sample):
    """The group (GROUPS) of a simulated background sample"""
    for group, prefixes in GROUPS.items():
        if sample.startswith(prefixes):
            return group
    raise ValueError(f"{sample}: in no background group")


def simulated(background, key, keep=(), **where):
    """(sumw, sumw2, {group: sumw}) of one box over the simulated background samples"""
    w = w2 = 0.0
    groups = dict.fromkeys(GROUPS, 0.0)
    for sample, boxes in background.items():
        x, x2 = boxes[key].project(keep, **where)
        w, w2 = w + x, w2 + x2
        groups[background_group(sample)] = groups[background_group(sample)] + x
    return w, w2, groups


def simulated_ratio(background, channel, set_, window, side="signal", keep=(), **where):
    """(ratio, sigma, n_eff of the isolated box, n_eff of the non-isolated one) of a set over the
    simulated background, as notebook 03 computes them: the error from the sums of squared
    weights. With keep, arrays over the kept axes; nan where a box is empty."""
    iso, non = ("A", "B") if side == "signal" else ("C", "D")
    a, a2, _ = simulated(background, (channel, set_, window, iso), keep, **where)
    b, b2, _ = simulated(background, (channel, set_, window, non), keep, **where)
    a, a2, b, b2 = (np.asarray(x, dtype=float) for x in (a, a2, b, b2))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((a > 0) & (b > 0), a / b, np.nan)
        out = (r, r * np.sqrt(a2 / a ** 2 + b2 / b ** 2), np.where(a2 > 0, a ** 2 / a2, 0.0),
               np.where(b2 > 0, b ** 2 / b2, 0.0))
    return out if keep else tuple(float(x) for x in out)


# --- the study's campaign (iso_ratio_v1, simulation only) -----------------------------------------
CAMPAIGN_DIR = f"{EOS}/iso_ratio_v1"
# the iso_ratio_* histograms (sidm/definitions/hists.py) by short name, and the axes each adds
CAMPAIGN_HISTS = {"lj1_origin": ("lj1_origin",), "lj0_origin": ("lj0_origin", "lj0_mass"),
                  "btag": ("lj0_btag", "lj0_flavour"), "pt": ("lj0_pt", "lj1_pt")}
CAMPAIGN_KEYS = tuple((s, w, r) for s in SETS for w in ("VR", "low") for r in REGIONS)
# the bins of the origin axes (hists.LJ_ORIGINS), -1 (no generator information) in the underflow
ORIGINS = ("no information", "unmatched or not prompt", "prompt lepton", "prompt photon",
           "heavy-flavour decay", "light or unknown", "mixed")


def read_campaign(directory=CAMPAIGN_DIR, signal=False):
    """{"background": {name: {sample: {key: Box}}}, "signal": {name: {point: {key: Box}}}} of the
    iso_ratio_* histograms of the study's campaign, by short name (CAMPAIGN_HISTS): every set and
    region in the VR window and below 150 GeV, nominal weights, the signal (read only if signal)
    at the 1 fb reference. The DYJetsToMuMu samples are left out. Stops at a data sample."""
    out = {kind: {name: {} for name in CAMPAIGN_HISTS} for kind in ("background", "signal")}
    for url in ss.list_coffea(directory):
        if not signal and dt.parse_signal_name(os.path.basename(url)[:-len(".coffea")]):
            continue
        for sample, sample_out in dt.read_coffea(url).items():
            if not dt.is_simulation(sample, sample_out):
                raise BlindingError(f"{url}: {sample} is data")
            kind = "signal" if dt.parse_signal_name(sample) is not None else "background"
            if sample in ss.EXCLUDED_BACKGROUNDS or (kind == "signal" and not signal):
                continue
            for name in CAMPAIGN_HISTS:
                boxes = {}
                for ch in CHANNELS:
                    boxes.update(extract(sample_out["hists"][f"iso_ratio_{name}_{ch[3:]}"], ch,
                                         CAMPAIGN_KEYS, True))
                out[kind][name][sample] = boxes
    return out


# --- numbers and tables for the deck ------------------------------------------------------------
FRAG_DIR = os.path.join(STUDY_DIR, "slides", "fragments")


def pm(value, sigma, digits=None):
    """'value \\pm sigma' for the deck, at 3 decimals for errors below 0.095 and 2 otherwise"""
    digits = (3 if sigma < 0.095 else 2) if digits is None else digits
    return f"{value:.{digits}f} \\pm {sigma:.{digits}f}"


def p_text(p):
    """A p-value for the deck (math mode): two significant figures, as a power of ten below 0.001"""
    if p < 1e-3:
        mantissa, exponent = f"{p:.0e}".split("e")
        return f"{mantissa} \\times 10^{{{int(exponent)}}}"
    return f"{p:.2g}"


def tabular(colspec, header, rows, rules=()):
    """A booktabs tabular: header and rows are lists of LaTeX cells; a midrule goes before the
    rows whose index is in rules"""
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + r" \\",
             "\\midrule"]
    for i, row in enumerate(rows):
        if i in rules:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def macros(numbers):
    """The numbers ({key: LaTeX}) as definitions the deck reads with \\nm{key}"""
    return "".join(f"\\expandafter\\def\\csname nm@{k}\\endcsname{{{v}}}\n"
                   for k, v in numbers.items())


def write_fragment(text, name):
    """Write a LaTeX fragment (a table or the macros of the numbers) into slides/fragments"""
    os.makedirs(FRAG_DIR, exist_ok=True)
    path = os.path.join(FRAG_DIR, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


# --- figures -------------------------------------------------------------------------------------
COLOURS = {"PP": "#555555", "PD": "#c67b00", "DP": "#2a78d6", "DD": "#1baf7a"}
MARKERS = {"PP": "o", "PD": "s", "DP": "^", "DD": "D"}
CHANNEL_COLOURS = {"SR_2mu2e": "#222222", "SR_4mu": "#8e44ad"}
LUMI = 59.83
SET_TICKS = (("PP", "VR", "PP"), ("PD", "VR", "PD"), ("DP", "VR", "DP"),
             ("DD", "low", "DD\n< 150"), ("DD", "high", "DD\n" + r"$\geq$" + " 150"))
HIT_TITLES = {"SR_2mu2e": "missing inner hits of the egamma-type LJ",
              "SR_4mu": "pixel hits of the subleading LJ"}


def cms(ax, lumi=True, data=True, **kwargs):
    """The CMS label of a data figure, or of a simulation one (data False); lumi False leaves the
    luminosity (the energy, in simulation) to another panel (lumi_text), where the two labels
    would overlap on a narrow panel"""
    if not lumi:
        kwargs["rlabel"] = ""
    if not data:
        kwargs.setdefault("rlabel", "(13 TeV)")
        return hep.cms.label(ax=ax, data=False, llabel="Simulation Work in progress", **kwargs)
    return hep.cms.label(ax=ax, data=True, llabel="Work in progress", lumi=LUMI, com=13, **kwargs)


def lumi_text(ax, data=True):
    """The luminosity alone (the energy alone, in simulation), for the panels after the first"""
    text = f"{LUMI} fb$^{{-1}}$ (13 TeV)" if data else "(13 TeV)"
    ax.text(1.0, 1.01, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=22)


def save(fig, name):
    """Write a figure as PDF into slides/figures, where the deck reads it"""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _point(ax, x, iso, non, colour, marker, filled):
    """Draw one isolation ratio with its 68% interval; return the interval's top (0 if no ratio)"""
    if non <= 0:
        return 0.0
    r, lo, hi = odds(iso, non)
    ax.errorbar([x], [r], yerr=[[r - lo], [hi - r]], fmt=marker, color=colour, mec=colour,
                mfc=colour if filled else "white", ms=12, mew=2, lw=2, capsize=0)
    return hi


def _side_legend(ax, loc="upper right", extra=()):
    """Legend of the filled (signal side) and open (control side) markers"""
    handles = [plt.Line2D([], [], marker="o", ls="none", color="black", ms=11,
                          label=r"signal side of $|\Delta\phi|$ (A/B)"),
               plt.Line2D([], [], marker="o", ls="none", color="black", mfc="white", mew=2, ms=11,
                          label=r"control side of $|\Delta\phi|$ (C/D)"), *extra]
    ax.legend(handles=handles, loc=loc, fontsize=18, frameon=False)


def plot_set_ratios(boxes):
    """Figure: the isolation ratio of each set, A/B (filled) and C/D (open), in both channels;
    dashed: PP's A/B"""
    plt.style.use(hep.style.CMS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, ch in zip(axes, CHANNELS):
        top = 0.0
        for x, (s, win, _) in enumerate(SET_TICKS):
            for side, dx, filled in (("signal", -0.13, True), ("control", 0.13, False)):
                if (ch, s, win, "A" if side == "signal" else "C") not in APPROVED:
                    ax.text(x + dx, 0.08, "A not read", rotation=90, ha="center", va="bottom",
                            fontsize=15, color="0.4")
                    continue
                top = max(top, _point(ax, x + dx, *iso_non(boxes, ch, s, win, side), COLOURS[s],
                                      MARKERS[s], filled))
        ax.axhline(odds(*iso_non(boxes, ch, "PP", "VR"))[0], ls="--", lw=1.5, color=COLOURS["PP"])
        ax.set_xticks(range(len(SET_TICKS)), [t for _, _, t in SET_TICKS], fontsize=19)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlim(-0.6, len(SET_TICKS) - 0.4)
        ax.set_ylim(0, min(1.15 * top, 3.0))
        ax.set_ylabel("isolated / non-isolated")
        ax.text(0.04, 0.95, LABELS[ch], transform=ax.transAxes, fontsize=28, va="top")
    _side_legend(axes[0], extra=[plt.Line2D([], [], ls="--", color=COLOURS["PP"], label="PP, A/B")])
    cms(axes[0], lumi=False)
    lumi_text(axes[1])
    fig.tight_layout()
    return fig


def plot_lj1_categories(boxes):
    """Figure: the isolation ratio of LJ0 against LJ1's displacement variable, from prompt (PP) to
    displaced (PD, per bin), A/B (filled) and C/D (open), with the events of each category"""
    plt.style.use(hep.style.CMS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    caps = {"SR_2mu2e": 2.2, "SR_4mu": 3.6}   # a few small categories have long error bars
    for ax, ch in zip(axes, CHANNELS):
        top = 0.0
        cats = list(zip(lj1_categories(boxes, ch, "signal"), lj1_categories(boxes, ch, "control")))
        for x, ((_, s, a, b), (_, _, c, d)) in enumerate(cats):
            top = max(top, _point(ax, x - 0.12, a, b, COLOURS[s], MARKERS[s], True),
                      _point(ax, x + 0.12, c, d, COLOURS[s], MARKERS[s], False))
        ax.set_xticks(range(len(cats)), [f"{lab}\nn = {a + b + c + d:.0f}" for (lab, _, a, b),
                                         (_, _, c, d) in cats], fontsize=17)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_ylim(0, min(1.15 * top, caps[ch]))
        ax.set_xlabel(HIT_TITLES[ch], fontsize=22)
        ax.set_ylabel("isolated / non-isolated")
        ax.text(0.04, 0.95, LABELS[ch], transform=ax.transAxes, fontsize=28, va="top")
        ax.axhline(odds(*iso_non(boxes, ch, "PP", "VR"))[0], ls="--", lw=1.5, color=COLOURS["PP"])
    sets = [plt.Line2D([], [], marker=MARKERS[s], ls="none", color=COLOURS[s], ms=11,
                       label=f"{s}") for s in ("PP", "PD")]
    _side_legend(axes[0], loc="upper left", extra=sets)
    axes[0].get_legend().set_bbox_to_anchor((0.0, 0.88), transform=axes[0].transAxes)
    cms(axes[0], lumi=False)
    lumi_text(axes[1])
    fig.tight_layout()
    return fig


def plot_strata(groups, inclusive):
    """Figure: PD's isolation ratio over PP's per bin of other variables, with each variable's
    Mantel-Haenszel common ratio; band: the inclusive ratio. groups: [(title, axis, bins,
    tables)], inclusive: (ratio, sigma)"""
    plt.style.use(hep.style.CMS)
    fig, ax = plt.subplots(figsize=(14, 5.6))
    x, ticks, labels = 0, [], []
    for k, (title, axis, bins, tables) in enumerate(groups):
        start = x
        for (lo, hi), cells in zip(bins, tables):
            if min(cells) > 0:
                r, s, _ = odds_ratio(*cells)
                ax.errorbar([x], [r], yerr=[[s], [s]], fmt="s", color=COLOURS["PD"], ms=12,
                            lw=2, capsize=0)
            ticks.append(x)
            labels.append(bin_label(axis, lo, hi))
            x += 1
        mh = mantel_haenszel(tables)[0]
        ax.text((start + x - 1) / 2, 0.97, f"{title}\ncommon ratio {mh:.2f}", ha="center",
                va="top", transform=ax.get_xaxis_transform(), fontsize=18)
        if k < len(groups) - 1:
            ax.axvline(x, color="0.8", lw=1)
        x += 1
    r, s = inclusive
    ax.axhspan(r - s, r + s, color=COLOURS["PD"], alpha=0.18, lw=0)
    ax.axhline(r, color=COLOURS["PD"], lw=1.5, label=f"all PD over all PP: {r:.2f} $\\pm$ {s:.2f}")
    ax.axhline(1, color="0.3", ls=":", lw=1.5)
    ax.set_xticks(ticks, labels, fontsize=16, rotation=25, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.9, x - 0.6)
    ax.set_ylim(0, 4.0)
    ax.set_ylabel("PD isolation ratio / PP's")
    ax.legend(loc="lower right", fontsize=18, frameon=False)
    cms(ax)
    fig.tight_layout()
    return fig


def plot_channel_comparison(entries):
    """Figure: a set's isolation ratio over PP's (A/B) in each channel. entries: [(label,
    {channel: (ratio, sigma)})]"""
    plt.style.use(hep.style.CMS)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for k, ch in enumerate(CHANNELS):
        for x, (_, values) in enumerate(entries):
            r, s = values[ch]
            ax.errorbar([x + (k - 0.5) * 0.24], [r], yerr=[[s], [s]], fmt="o" if k == 0 else "s",
                        color=CHANNEL_COLOURS[ch], ms=12, lw=2, capsize=0,
                        label=LABELS[ch] if x == 0 else None)
    ax.axhline(1, color="0.3", ls=":", lw=1.5)
    ax.set_xticks(range(len(entries)), [e[0] for e in entries], fontsize=19)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.6, len(entries) - 0.4)
    ax.set_ylim(0, 4.0)
    ax.set_ylabel("isolation ratio / PP's (A/B)")
    ax.legend(loc="upper left", fontsize=20, frameon=False)
    cms(ax)
    fig.tight_layout()
    return fig


def plot_mass(boxes, channel):
    """Figure: the isolation ratio per m_LJLJ bin of one channel's VRs, signal side (left, A/B) and
    control side (right, C/D), PP, PD and DP"""
    plt.style.use(hep.style.CMS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    sets = ("PP", "PD", "DP")
    for ax, side in zip(axes, ("signal", "control")):
        top = 0.0
        for k, s in enumerate(sets):
            iso, non = iso_non(boxes, channel, s, "VR", side, keep=("ljlj_mass",))
            for x, (a, b) in enumerate(zip(iso, non)):
                top = max(top, _point(ax, x + (k - 1) * 0.15, a, b, COLOURS[s], MARKERS[s],
                                      side == "signal"))
        ax.set_ylim(0, min(1.15 * top, 4.0))
        ax.set_ylabel("A/B" if side == "signal" else "C/D")
        ax.text(0.04, 0.95, f"{LABELS[channel]}, {side} side", transform=ax.transAxes,
                fontsize=22, va="top")
        ax.set_xticks(range(3), ["150–200", "200–300", "300–400"], fontsize=19)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel(r"$m_{LJLJ}$ [GeV]")
    handles = [plt.Line2D([], [], marker=MARKERS[s], ls="none", color=COLOURS[s], ms=11, label=s)
               for s in sets]
    cms(axes[0], lumi=False)
    lumi_text(axes[1])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=19, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    return fig


def plot_iso0_shares(boxes, channel="SR_2mu2e", sets=("PP", "PD")):
    """Figure: the share of each bin of LJ0's isolation per m_LJLJ bin, signal side of the VRs"""
    plt.style.use(hep.style.CMS)
    fig, axes = plt.subplots(1, len(sets), figsize=(14, 5.6), sharey=True)
    shades = ("#c6dbef", "#6baed6", "#2171b5", "#08306b")
    for ax, s in zip(axes, sets):
        iso = boxes[(channel, s, "VR", "A")].project(("ljlj_mass", "iso0"))[0]
        non = boxes[(channel, s, "VR", "B")].project(("ljlj_mass", "iso0"))[0]
        bins = boxes[(channel, s, "VR", "A")].bins["iso0"] + boxes[(channel, s, "VR", "B")].bins["iso0"]
        counts = np.concatenate([iso, non], axis=1)
        shares = counts / counts.sum(axis=1, keepdims=True)
        bottom = np.zeros(len(shares))
        for k, (lo, hi) in enumerate(bins):
            ax.bar(range(len(shares)), shares[:, k], bottom=bottom, color=shades[k], width=0.6,
                   edgecolor="white", lw=2, label=f"{bin_label('iso0', lo, hi)}")
            if k in (0, len(bins) - 1):
                for x, (b0, v) in enumerate(zip(bottom, shares[:, k])):
                    ax.text(x, b0 + v / 2, f"{100 * v:.0f}%", ha="center", va="center",
                            fontsize=18, color="black" if k == 0 else "white")
            bottom += shares[:, k]
        ax.set_xticks(range(len(shares)), ["150–200", "200–300", "300–400"])
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlabel(r"$m_{LJLJ}$ [GeV]")
        ax.set_ylim(0, 1.2)
        ax.text(0.03, 0.97, f"{LABELS[channel]}, {s}, signal side", transform=ax.transAxes,
                fontsize=22, va="top")
    axes[0].set_ylabel("share of events")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles[::-1], labels[::-1], title="isolation\nof LJ0", loc="center left",
                    bbox_to_anchor=(1.01, 0.5), fontsize=18, title_fontsize=18, frameon=False)
    cms(axes[0], lumi=False)
    lumi_text(axes[-1])
    fig.tight_layout()
    return fig


# --- figures of the campaign (simulation) --------------------------------------------------------
# The categories of the composition figures in stacking order, with their colours: Okabe-Ito for
# the origins and the hadron flavour (categories that colour-blind readers can tell apart), one
# blue ramp for the b score (an ordered scale), grey where nothing is known
ORIGIN_COLOURS = ("#bbbbbb", "#e69f00", "#56b4e9", "#009e73", "#d55e00", "#0072b2", "#cc79a7")
BTAG_LABELS = ("no matched jet", "below loose", "loose", "medium", "tight")
BTAG_COLOURS = ("#bbbbbb", "#c6dbef", "#6baed6", "#2171b5", "#08306b")
FLAVOUR_LABELS = ("no matched jet", "light", "c", "b")
FLAVOUR_COLOURS = ("#bbbbbb", "#0072b2", "#009e73", "#d55e00")


def percents(w):
    """Percent of each bin of w (zeros if w is empty)"""
    w = np.asarray(w, dtype=float)
    return 100 * w / w.sum() if w.sum() > 0 else np.zeros_like(w)


def n_eff(w, w2):
    """Effective number of events of a sum of weights, (sum w)^2 / sum w^2"""
    total2 = float(np.sum(w2))
    return float(np.sum(w)) ** 2 / total2 if total2 > 0 else 0.0


def fold(w, axis):
    """The flow bins of an extra axis of the campaign as the categories of the figures: the
    origin axes and the hadron flavour without their overflow, which is empty, and the b score
    with its overflow (a score of exactly 1) in the tight bin"""
    w = np.asarray(w, dtype=float)
    if axis == "lj0_btag":
        return np.append(w[:-2], w[-2] + w[-1])
    return w[:-1]


def _ink(colour):
    """Black or white, whichever reads better on the colour"""
    r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"


def plot_composition(panels, rows, channel, widths=None):
    """Figure: one panel per variable, a 100% stacked bar per row. panels: [(title, labels,
    colours, {row: sumw})]; rows: [(row, label)], drawn top to bottom; widths: the relative panel
    widths (wider for longer legends). Categories empty in every row are left out, and segments
    of 10% or more carry their share. Sized to be read at the width of a slide."""
    plt.style.use(hep.style.CMS)
    widths = widths or [1.0] * len(panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * sum(widths), 2.6 + 0.95 * len(rows)),
                             sharey=True, gridspec_kw={"width_ratios": widths})
    for ax, (title, labels, colours, values) in zip(np.atleast_1d(axes), panels):
        keep = [k for k in range(len(labels)) if any(values[row][k] > 0 for row, _ in rows)]
        for k in keep:
            pct = np.array([percents(values[row])[k] for row, _ in rows])
            left = np.array([percents(values[row])[:k][[j for j in keep if j < k]].sum()
                             for row, _ in rows])
            ax.barh(range(len(rows)), pct, left=left, color=colours[k], height=0.66,
                    edgecolor="white", lw=2, label=labels[k])
            for y, (x0, v) in enumerate(zip(left, pct)):
                if v >= 10:
                    ax.text(x0 + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=19,
                            color=_ink(colours[k]))
        ax.set_xlim(0, 100)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel(f"{title} [%]", fontsize=20)
        ax.tick_params(axis="x", labelsize=19)
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=19,
                  frameon=False, handlelength=0.9, columnspacing=0.8, handletextpad=0.4)
    axes = np.atleast_1d(axes)
    axes[0].set_yticks(range(len(rows)), [label for _, label in rows], fontsize=20)
    axes[-1].text(1.0, 1.01, f"{LABELS[channel]} (13 TeV)", transform=axes[-1].transAxes,
                  ha="right", va="bottom", fontsize=22)
    fig.tight_layout()
    cms(axes[0], lumi=False, data=False)    # after the layout, which would move its two parts apart
    return fig
