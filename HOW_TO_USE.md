# How to use the code and data of "The window that survives: detectability of gravitational-wave echoes after horizon backreaction"

This repository reproduces the figures, tables and numbers of the paper (arXiv:2611.41157). It contains

* the simulation code (Kerr ringdown packet → near-horizon Boltzmann surface → backreaction-filtered echo → SNR and population counts),
* the scripts that make every figure and table,
* the outputs of every run used in the paper, so that all figures and tables can be remade without repeating the simulations,
* the paper (`paper/echo_article_v5.pdf`), its LaTeX source and the template it is generated from.

The codes are named by the abbreviations of Table XIV of the paper (given in brackets below).

## 1. Folder layout

| path | content |
|---|---|
| `paper/echo_article_v5.pdf` | the paper |
| `paper/echo_article_v5.tex` | LaTeX source, **generated** from `paper/echo_article_v5_template.tex` by `code/fill_v5.py` (edit the template, not this file) |
| `paper/echo_article_v5_template.tex` | manuscript with a `<<KEY>>` marker for every number and table entry |
| `paper/echo_article_v5_numbers.json` | all numbers inserted into the text |
| `paper/echo_article_v5.bib`, `paper/echo_article_v5.bbl` | references (BibTeX source and the generated list) |
| `paper/figures/` | the 16 figure files of the paper |
| `code/` | all Python scripts (Sec. 5) |
| `code/checks/` | numerical checks quoted in the paper and their output files (`checks/evidence/`) |
| `code/net_normalisation/` | measured H1/L1 noise spectra at GW231123 and the outputs of the net-energy study (NNG, Sec. VI) |
| `runs/` | run outputs (Sec. 4) |
| `populations/` | input catalogues: `klein16/` (30 Klein et al. 2016 massive-BH catalogue realisations, `pop3__*.out`, `Q3_nodelays__*.out`, `Q3_delays__*.out`, with their SHA-256 in `CHECKSUMS.json`), `gwtc/confident_bbh.json` (confident LVK BBHs from GWOSC), `barausse23/HS-nod-SN-high-accr.npz` (PTA-calibrated massive-BH model of Barausse et al. 2023 in compact weighted form; `barausse23/CHECKSUMS.json` lists md5, entry counts and rates of all 19 files of that release, of which only this one is stored), `gwtc5/` and `gwtc4/` (population-posterior samples of the LVK Default BBH model, GWTC-5.0 and GWTC-4.0) |
| `build_v5.sh` | figures, tables, filled manuscript and PDF from the run outputs |
| `run_full_pipeline.sh`, `run_variant.sh`, `resume_variant.sh`, `run_convergence.sh`, `run_greybody_tests.sh` | simulation drivers |
| `README.md` | overview, list of codes, data sources |

## 2. Installation

Python 3.11 and NumPy 2.0 or later are required (the codes call `np.trapezoid`). The stored results were produced with

```
numpy 2.3.5   scipy 1.16.3   matplotlib 3.11.2   sympy 1.14.0   h5py 3.16.0   requests
pycbc 2.11.0  lalsuite 7.26.16 (lal 7.7.1, lalsimulation 6.2.1, lalinference 4.1.10)
qnm 0.4.4     numba 0.68.1   astropy 8.0.2
```

and `environment.yml` pins these versions:

```bash
conda env create -f environment.yml
conda activate gwecho
```

The shell drivers are stored with the executable bit. If a download or an unpacking tool has dropped it, call them as `bash build_v5.sh` etc., or run `chmod +x *.sh` once.

Optional:
* `gwsurrogate` (multipole study, Sec. VII): `pip install --no-build-isolation gwsurrogate gwtools scikit-learn`, then in Python
  `import gwsurrogate; gwsurrogate.catalog.pull('NRHybSur3dq8')`.
* LaTeX: `latexmk` (TeX Live with REVTeX 4.2) or `tectonic`; `build_v5.sh` uses whichever is available.

All scripts are run from `code/` (the drivers change to it themselves). Units inside the code: G = c = 1, times and lengths in units of the remnant mass M_f.

## 3. Reproducing the paper from the stored run outputs

```bash
./build_v5.sh
```

This needs no new simulation (about 1.5 h on 12 cores, mostly the population counts). The steps, in the order of `build_v5.sh`:

1. Survivor SNR tables of the reference sources and templates (BRD), then the re-formed surface gain G(M, φ0) and stability index of every template (RFC); all detectability scripts read the output of RFC.
2. Figures of the survivor, the dip and the re-formed surface: BDF (Figs. 3, 5, 7), RFC (Fig. 6), SCF (Fig. 2), MKF (Figs. 14, 15), WCO (Fig. 12), MCF (Fig. 4), IEF (Fig. 1).
3. Tables and numbers: RBC (Tables II, XII, Fig. 16), SUM, WFP (Table III), PFC and STC (Table VII, spin interpolation of Sec. VI), SNG (Table I), IPC (Appendix G), CMS and MMQ (Sec. V), HLN (Appendix D), ZPP (Appendix G), ARC (Sec. III), NNG (Sec. VI), RGP and CMR (Sec. V).
4. Populations: RRP runs POP for all scenarios (Tables IV, V, XIII, Fig. 8); GWW (Fig. 9). RRP starts 14 runs of POP, at most `ECHO_POP_NPAR` = 4 at a time, which write 22 sets; the counts are evaluated at a Boltzmann reflectivity phase common to all sources (256 phases; min, median, max and mean in the key `phase`). The comparison of all models of Barausse et al. (2023) (Table XIII) needs the full release, which is not stored here because of its size: `python prepare_barausse23.py fetch all && python prepare_barausse23.py prepare all` downloads it (2 GB, with md5 checks); without it the stored outputs of that set are kept.
5. Convergence and window tables: CVT (Table XI), WSE (Table IX, Fig. 11); the multipole study MSV and MFG (Table VI, Fig. 10) from the stored single-mode runs.
6. Copy of the figures to `paper/figures/`, FIL (fills the template), LaTeX.

To check that the stored outputs reproduce the paper text exactly, run FIL alone and compare:

```bash
cd code
python fill_v5.py --run ../runs/V0 --pre-run ../runs/I0 --gw-run ../runs/GW231123 --gw-pre-run ../runs/IG --runs ../runs --template ../paper/echo_article_v5_template.tex --out /tmp/check.tex
cmp /tmp/check.tex ../paper/echo_article_v5.tex && echo identical
```

## 4. Re-running the simulations

The main simulation is `code/kerr_echo_pipeline.py` (KEP). For a given binary it

1. generates the IMR waveform (pycbc, default IMRPhenomT), the remnant (M_f, χ_f) and the Kerr QNMs (`qnm`);
2. evolves the 1+1 time-domain s = −2 Teukolsky equation and injects the ingoing post-merger packet shaped by the ringdown ψ4;
3. solves the frequency-domain Teukolsky equation for the exact barrier reflection and transmission (greybody factor Γ, R_BH) with phases;
4. solves for the hole that absorbs the packet (hole before absorption, Eq. (7)), places the Boltzmann surface R = exp(−|ω − mΩ_H|/2T_H) e^{iφ0} at the Planck proper distance and builds the echo transfer function, the echoes and the IMR+echo template;
5. (stage 7) applies the backreaction escape filter S(k) (k_c = π/L*, equal-area mapping) and computes the survivor and its SNR in eleven detectors (BRD).

Outputs in `runs/<NAME>/`: `params.json`, `params_for_backreaction.json`, `echo_spectra.npz`, `barrier_grid.pkl`, `td_run.npz`, `backreaction/`, logs and quick-look figures.

### Main options of `kerr_echo_pipeline.py`

| option | meaning (default) |
|---|---|
| `--source M1 M2 S1Z S2Z DMPC` | component masses [Msun], aligned spins, distance [Mpc]; without `--redshift` they are detector-frame masses (default source: GW150914-like, see "Mass convention") |
| `--redshift z` | source redshift; the masses are then source-frame and every step uses the detector-frame masses (1+z) m |
| `--f-lower f` | starting frequency of the IMR waveform [Hz] (20) |
| `--approximant` | pycbc time-domain approximant (IMRPhenomT) |
| `--ramp-centre`, `--ramp-start`, `--ramp-length` | post-merger window (centre 0 M after the peak, length 8 M) |
| `--drs`, `--td-domain` | time-domain grid spacing (0.05 M) and r* range (−150 350) |
| `--barrier-dw`, `--barrier-dk`, `--barrier-rsmax`, `--barrier-rsdec` | barrier-solver resolution and integration ranges |
| `--dw` | frequency step of the spectra (1e-4 /M) |
| `--remnant-mass`, `--remnant-chi` | override the remnant |
| `--absorbing-hole` | evaluate the model on the hole BEFORE absorption (runs `I0`, `IG`): `--remnant-mass/--remnant-chi` are then that hole (M_i, χ_i), and the packet is normalised on it |
| `--progenitor-of RUN`, `--chi-max` | take the hole before absorption (M_i, χ_i) from RUN instead of solving for it (single-mode runs); upper limit of χ_i for the ε_E cap (0.998) |
| `--lam-omega` | freeze the spheroidal eigenvalue at this Mω (test run `V8_lamthr`) |
| `--mode-file`, `--ell`, `--emm` | single (ℓ, m) mode from `make_modes.py` |
| `--reuse-barrier` | reuse `barrier_grid.pkl` of the output folder if the frequency grid is identical |
| `--skip-stages` | skip stage 7 (templates, single-mode runs) |
| `--out DIR` | output folder |

`python kerr_echo_pipeline.py --help` prints all options; unknown options stop the script instead of starting a run.

### Runs of the paper (all single-threaded; run them in parallel if you have cores)

| command | output | used for |
|---|---|---|
| `./run_full_pipeline.sh` | `runs/V0` | default GW150914-like run (~25 min) |
| `cd code && python launch_batch.py A` (LBT) | `runs/V0`, `runs/GW231123`, `runs/T_chi0p40` … `T_chi0p95` | GW231123-like source (137 + 103 Msun, χ1z 0.5684, χ2z 0.5053, z = 0.39, 2.2 Gpc, f_lower 6 Hz) and the generic spin templates of the stellar-mass populations |
| `cd code && python launch_batch.py M` | `runs/T_chi0p73`, `T_chi0p84`, `T_chi0p795`, `T_chi0p81`, `T_chi0p825` | generic templates (65 Msun, mass ratio 0.8, equal aligned spins) at the remnant spins of the two reference sources and across 0.78–0.84: massive-BH catalogues, space-detector numbers, spin interpolation |
| `cd code && python launch_batch.py I` | `runs/I0`, `runs/IG` | both reference sources evaluated on the hole before absorption (Sec. III; ~20 min each) |
| `cd code && python launch_batch.py B` | `runs/V1`–`V5`, `V7`, `V8_lamthr`, `W_*` | convergence, eigenvalue and window tests (Tables IX, XI) |
| `./run_convergence.sh` | `runs/V1`–`V5`, `V7`, `runs/convergence_table.txt` | convergence table |
| `./run_greybody_tests.sh` | `runs/greybody_td/` | time- vs frequency-domain greybody factors (GTT, Appendix E) |
| `cd code && python make_modes.py --model NRHybSur3dq8 && python run_modes.py && python modes_factors.py && python modes_figure.py` | `runs/modes/` | multipole study, Sec. VII (~50 min on 11 cores) |

After re-running, `./build_v5.sh` regenerates every figure, table and number of the paper.

## 5. Scripts in `code/`

The abbreviations are those of Table XIV of the paper.

Pipeline and shared library

* KEP `kerr_echo_pipeline.py` — stages 1–7 above.
* EC `echo_common.py` — equal-area mapping, k_c, backreaction filters, hole before absorption, noise curves, Hanford–Livingston network response, SNRs.
* LBT `launch_batch.py` — starts the batches of KEP runs (`A`, `M`, `I`, `B`; Sec. 4).
* BRD `backreaction_detectability.py` — survivor and its SNRs against remnant mass (stage 7).

Survivor, dip and re-formed surface

* BDF `backreaction_dip_figures.py` — Figs. 3, 5, 7; dip depth, hump separation, x1.
* SCF `schematic_filter.py` — Fig. 2.  IEF `imr_echo_figure.py` — Fig. 1.  MCF `metric_choice_figure.py` — Fig. 4.
* ARC `arrival_reflection_check.py` (uses ABT `absorption_trajectory.py`) — reflection on the hole found at arrival (Sec. III).
* RFC `reformed_cavity.py` — re-formed gain G(M_f, χ_f, φ0) and stability index (Sec. V, Fig. 6).
* CMS `cavity_modes.py` — cavity (ergoregion) modes; MMQ `maggio_modes_quick.py [RUN_DIR]` compares them with Maggio et al. (2019).

Detectability and populations

* SNG `snr_gw231123.py` — ground-detector SNRs of the two reference sources (Table I).
* NNG `net_normalisation_gw231123.py` — GW231123-like echo with the net-energy normalisation (Sec. VI); inputs and outputs in `net_normalisation/`. GEP `net_normalisation/gwosc_event_psd.py` — the H1/L1 noise spectra measured at the event.
* RBC `robustness_checks.py` — Tables II, XII, Fig. 16.
* WFP `waterfall_plot.py` — SNR-8 reach (Table III).
* POP `population_rates.py` — expected numbers, loudest expected signal, Fig. 8, Tables IV, V, XIII; RRP `run_reformed_populations.py` runs it for all scenarios.
* GBM `gwtc_bbh_model.py` — Default BBH population model of GWTC-5.0 and GWTC-4.0; its posterior samples are extracted by EGH `extract_gwtc_hyper.py` from the LVK result file, which FTM `fetch_tar_member.py` fetches from Zenodo (only needed to rebuild `populations/gwtc5/` or `gwtc4/`).
* PB23 `prepare_barausse23.py fetch|prepare [MODEL ...|all]` — weighted catalogues of Barausse et al. (2023).
* FK16 `fetch_klein16.py` — catalogues of Klein et al. (2016) (copies included; verify against `populations/klein16/CHECKSUMS.json`).
* GWW `gwtc_waterfall.py` — confident LVK binaries (Fig. 9).

Multipoles, numerical checks and text

* RMD `run_modes.py` — single-mode pipeline runs (Sec. VII) on the single-mode waveforms of MKM `make_modes.py`; MSV `modes_survivor.py` and MFG `modes_figure.py` give Table VI and Fig. 10 from the mode factors of MFA `modes_factors.py`.
* WSE `window_sensitivity.py` — Table IX, Fig. 11; WCO `window_comparison.py` — Fig. 12.
* PSV `psd_validation.py` — noise curves (Appendix D, Table X, Fig. 13).
* MKF `make_figures.py` — Figs. 14, 15.
* CVT `convergence_table.py` — Table XI; GTT `greybody_td_test.py` — time-domain greybody factors (Appendix E).
* IPC `inband_phase_checks.py` — in-band phase of the reflectivity, absorption time (Appendix G).
* TDS `checks/check_td_solver.py` — free ringing of the evolution (Appendix E).
* HLN `checks/hl_network_check.py` — network response against `pycbc.detector` (Appendix D).
* ZPP `checks/zero_phase_precursor.py` — part of the zero-phase survivor before the echo time (Appendix G).
* PFC `checks/progenitor_fold_check.py` — roots of the mapping to the hole before absorption (Table VII); STC `checks/spin_transition_check.py` — the spin interpolation (Sec. VI).
* FIL `fill_v5.py` — inserts every number and table of the paper from the run outputs; SUM `summarize_numbers.py` prints a summary.
* CMR `checks/coherent_modes.py` — coherent reconstruction of the cavity modes (Sec. V); RGP `checks/reformed_gain_phase_check.py` — re-formed gain against the reflectivity phase (Sec. V).

## 6. Figure and table map

| item | file | script (run from `code/`) |
|---|---|---|
| Fig. 1 IMR + echo, both sources | `fig0_imr_echo.png` | IEF `python imr_echo_figure.py` |
| Fig. 2 filter schematic | `fig_filter_schematic.png` | SCF `python schematic_filter.py ../runs/V0 ../runs/V0/figs` |
| Fig. 3 surface, escape band, first reflection | `fig1_walls_and_escape.png` | BDF `python backreaction_dip_figures.py --out ../runs/V0 --out2 ../runs/GW231123 --figdir ../runs/V0/figs` |
| Fig. 4 Kerr background of the first reflection | `fig_metric_choice.png` | MCF `python metric_choice_figure.py` |
| Fig. 5 central envelope dip | `fig2_survivor_dip.png` | BDF (as Fig. 3) |
| Fig. 6 re-formed surface, cavity modes, stability | `fig_reformed_cavity.png` | RFC (full line in `build_v5.sh`) |
| Fig. 7 detectability | `fig3_survivor_detectability.png` | BDF (as Fig. 3) |
| Fig. 8 waterfall and populations | `fig5_waterfall_population.png` | RRP `python run_reformed_populations.py` (runs POP) |
| Fig. 9 confident LVK BBHs | `fig_gwtc_waterfall_2G.png` | GWW `python gwtc_waterfall.py --figdir ../runs/V0/figs` |
| Fig. 10 other multipoles | `fig_modes.png` | MFG `python modes_figure.py` |
| Fig. 11 threshold spectrum | `figA3_threshold_spectrum.png` | WSE `python window_sensitivity.py --runs ../runs --figdir ../runs/V0/figs` |
| Fig. 12 post-merger window | `figA1_window.png` | WCO `python window_comparison.py --out ../runs/V0/figs/figA1_window.png` |
| Fig. 13 noise curves | `figA2_psd_validation.png` | PSV `python psd_validation.py --out ../runs/psd_validation` (writes `psd_validation.png`, the same file) |
| Figs. 14, 15 ingoing packet, leak test | `fig1_ingoing_packet.png`, `fig2_leak_and_validation.png` | MKF `python make_figures.py --out ../runs/V0 --figdir ../runs/V0/figs` |
| Fig. 16 filter robustness | `fig4_robustness.png` | RBC `python robustness_checks.py --out ../runs/V0 --figdir ../runs/V0/figs` |
| Table I survivor SNRs | — | BRD (stage 7), RFC, SNG |
| Tables II, XII | — | RBC |
| Table III SNR-8 reach | — | WFP (runs V0, GW231123, T_chi0p90, T_chi0p73, T_chi0p84) |
| Tables IV, V, XIII population counts | — | RRP / POP |
| Table VI multipoles | — | MSV |
| Table VII holes before absorption | — | KEP, PFC |
| Table IX window | — | WSE |
| Table X noise curves | — | PSV |
| Table XI convergence | — | CVT |

Table VIII (status of the derivation steps) and Table XIV (codes) contain no computed numbers. All numbers in the text and tables are inserted by FIL; figures are written to `runs/V0/figs/` and copied to `paper/figures/` by `build_v5.sh`.

## 7. Conventions

* Default scenario: Boltzmann surface, re-formed after the absorption (N → ∞ round trips), quoted as the range over the Boltzmann reflectivity phase φ0 (median where one number is given).
* Packet normalisation: gross absorbed energy, ∫|dE_H/dω| dω = ε_E E_RD with ε_E = 1.
* Ground-based SNRs: optimal face-on source. LIGO (O4, design, A+) is the Hanford–Livingston network at its best sky position: `echo_common.all_psds()` returns for these keys the effective network noise S_n/W², and POP uses the network orientation distribution (`hl_network()['samples']`). Advanced Virgo, KAGRA, ET-D and CE are single interferometers with the source overhead. Space detectors (LISA, Taiji, TianQin, DECIGO): sky- and polarisation-averaged noise curves; Taiji is `echo_common.taiji_psd` (Liu, Ruan & Guo 2023, 4-yr confusion noise).
* Boltzmann reflectivity phase φ0: single-source numbers use the gain G(M, χ_f, φ0) at the mass and spin of that source, with min/median/max over 2048 phases. Population counts use one phase common to all sources: they are computed for each of 256 phases and quoted as min–max and median.
* The surface is linearly stable for all remnant spins used (stability index s < 1, Fig. 6).

### Hole before and after absorption

(M_f, χ_f) of the IMR waveform is the hole *after* the absorption of the ingoing packet. Every default run (`V0`, `GW231123`, `T_chi*`, convergence, window and mode runs) is evaluated on that remnant: time-domain packet, barrier data, threshold, Boltzmann factor, Planck-distance surface and band centre. KEP solves for the hole that absorbs the packet, (M_i, χ_i) with M_i + E_in = M_f and J_i + ΔJ = J_f, where E_in and ΔJ are the horizon fluxes of the packet onto (M_i, χ_i) and the gross flux onto it is ε_E E_RD (`echo_common.progenitor`); if no root with χ_i ≤ 0.998 exists, ε_E is lowered to the largest value that has one. L* and k_c come from the equal-area sphere in the geometry of (M_i, χ_i), measured from its Planck-distance surface; all lengths are stored in units of M_f. The block `pre_absorption_mapping` of `params_for_backreaction.json` holds M_i, χ_i (`M_pre_msun`, `chi_pre`), `ratio` = M_f/M_i, the increments, `eps_E_cap`, `amp_factor` and L*, k_c in units of M_i. FIL reads the default runs for everything in the paper and the runs on the hole before absorption (`I0`, `IG`) for the comparison of Sec. III.

### Mass convention

`M_f` is the detector-frame (redshifted) remnant mass and `M_f^src = M_f/(1+z)` the source-frame mass. Every step of the calculation uses `M_f`: the waveform, the Kerr quantities (r_±, Ω_H, T_H, tortoise coordinate, k), the Boltzmann reflectivity, the backreaction and the Planck-distance surface, Δt_echo ≃ 4 M_f (1 + 1/sqrt(1 − χ_f²)) ln(M_f/l_p). The source-frame mass is used only to specify sources and populations (catalogue masses are source-frame and are multiplied by 1+z before any calculation).

Reference sources: GW150914-like, 36 + 29 Msun at z = 0.09, D_L = 410 Mpc, detector-frame 39.24 + 31.61 Msun, M_f = 67.21 Msun (M_f^src = 61.66 Msun), the default source of KEP. GW231123-like: 137 + 103 Msun at z = 0.39, D_L = 2.2 Gpc, M_f = 311 Msun (M_f^src = 224 Msun): `--source 137 103 0.5684 0.5053 2200 --redshift 0.39`. The reference mass of the SNR tables is 67 Msun.

### References

The reference list is `paper/echo_article_v5.bib` (BibTeX, `apsrev4-2` style of REVTeX 4.2). `latexmk -pdf echo_article_v5.tex` and `tectonic echo_article_v5.tex` run BibTeX themselves; by hand: `pdflatex`, `bibtex echo_article_v5`, `pdflatex`, `pdflatex`. FIL stops if a cited key has no entry or an entry is not cited.
