#!/usr/bin/env bash
# Reproduces the results of arXiv:2611.41157 from the stored runs: figures -> paper/figures, every number and table -> paper/echo_article_v5.tex (fill_v5.py), PDF (latexmk or tectonic)
set -euo pipefail
cd "$(dirname "$0")/code"
export XDG_CONFIG_HOME=$PWD/astropy_cfg XDG_CACHE_HOME=$PWD/astropy_cache; mkdir -p astropy_cfg/astropy astropy_cache/astropy   # astropy/pycbc config inside the package (astropy uses these only if the astropy/ sub-directories exist)
# Bookkeeping: the IMR remnant (M_f, chi_f) is the hole AFTER absorption. Default runs (on the remnant, with the mapping to the hole before absorption): V0, GW231123, T_chi0p40..0p95,
# convergence V1-V5, V7, V8_lamthr, windows W_*.  Runs on the hole BEFORE absorption (Sec. III): I0, IG (python launch_batch.py I).
T="../runs/T_chi0p40 ../runs/T_chi0p55 ../runs/T_chi0p65 ../runs/V0 ../runs/T_chi0p78 ../runs/T_chi0p795 ../runs/T_chi0p81 ../runs/T_chi0p825 ../runs/GW231123 ../runs/T_chi0p90 ../runs/T_chi0p95"
TM="../runs/T_chi0p73 ../runs/T_chi0p84"   # generic templates at the spins of the two reference sources (python launch_batch.py M): used for the massive-BH catalogues and for every space-detector number of the text
for r in V0 GW231123 I0 IG T_chi0p73 T_chi0p84; do python backreaction_detectability.py --npz ../runs/$r/echo_spectra.npz --params ../runs/$r/params_for_backreaction.json --out ../runs/$r/backreaction --tau0 -4.0 --wlen 8.0 > ../runs/$r/stage7.log; done   # stage 7 (survivor SNR tables)
for r in $T $TM ../runs/I0 ../runs/IG; do python reformed_cavity.py --run $r > $r/reformed_cavity.log; done   # re-formed surface gains G(M, phi0) of every template and of the bracket runs; read by all detectability scripts
python reformed_cavity.py --run ../runs/V0 --run2 ../runs/GW231123 --figdir ../runs/V0/figs --loop-runs $T   # Fig. 6 (re-formed surface, stability index against spin)
python backreaction_dip_figures.py --out ../runs/V0 --out2 ../runs/GW231123 --figdir ../runs/V0/figs   # Figs. 3, 4, 7 for both reference sources
python backreaction_dip_figures.py --out ../runs/I0 --out2 ../runs/IG --figdir ../runs/I0/figs > ../runs/I0/dip.log   # the same on the holes before absorption (bracket numbers)
python schematic_filter.py ../runs/V0 ../runs/V0/figs                  # Fig. 2
python make_figures.py --out ../runs/V0 --figdir ../runs/V0/figs
python window_comparison.py --out ../runs/V0/figs/figA1_window.png
python robustness_checks.py --out ../runs/V0 --figdir ../runs/V0/figs > ../runs/V0/robust.log
python robustness_checks.py --out ../runs/T_chi0p73 --figdir ../runs/T_chi0p73/figs > ../runs/T_chi0p73/robust.log   # cosmology rows of the space detectors (generic template)
python summarize_numbers.py --out ../runs/V0 --figdir ../runs/V0/figs > ../runs/V0/numbers.txt
for r in V0 GW231123 T_chi0p90 T_chi0p73 T_chi0p84; do python waterfall_plot.py --out ../runs/$r --figdir ../runs/$r/figs --nm 64 --nz 64; done   # reach table (all eleven detectors, three spins; space rows from the generic templates T_chi0p73, T_chi0p84)
python checks/progenitor_fold_check.py > ../runs/V0/progenitor_fold.log && python checks/spin_transition_check.py > ../runs/V0/spin_transition.log   # the three roots of the hole before absorption near chi_f = 0.81, and the spin-interpolation test across 0.78-0.84 (checks/evidence/progenitor_fold.json, spin_transition_templates.json; read by fill_v5.py)
python snr_gw231123.py ../runs/GW231123 20.7 && python snr_gw231123.py ../runs/V0 24.4 && python snr_gw231123.py ../runs/IG 20.7 && python snr_gw231123.py ../runs/I0 24.4   # ground-detector SNRs of the two reference sources (default and bracket)
python inband_phase_checks.py --out ../runs/V0 > ../runs/V0/inband_phase.log   # in-band phase test, absorption time (Appendix G)
python cavity_modes.py --out ../runs/V0                         # cavity (ergoregion) modes in the echo spectra
python maggio_modes_quick.py > ../runs/V0/maggio.log             # Maggio et al. Eqs. (29)-(30) vs exact barrier data (GW150914-like remnant)
python maggio_modes_quick.py ../runs/GW231123 > ../runs/GW231123/maggio.log   # the same for the GW231123-like remnant
python imr_echo_figure.py                                        # Fig. 1 (IMR + re-formed echo, dip check)
python checks/hl_network_check.py                                 # LIGO Hanford-Livingston network response vs pycbc.detector (checks/evidence/hl_network.json; read by fill_v5.py)
python checks/reformed_gain_phase_check.py > ../runs/V0/gain_phase.log   # Sec. V: why the re-formed gain of the GW231123-like source can fall below one (checks/evidence/reformed_gain_phase.json; read by fill_v5.py)
python checks/zero_phase_precursor.py > ../runs/V0/zero_phase.log   # Appendix G: how much of the zero-phase survivor precedes the merger; wavelength of the band against the cavity depth (checks/evidence/zero_phase_precursor.json; read by fill_v5.py)
python checks/coherent_modes.py V0 && python checks/coherent_modes.py I0        # mode-interference check (checks/evidence/coherent_modes*.json; read by fill_v5.py)
python arrival_reflection_check.py > ../runs/V0/arrival_reflection.log   # Sec. III: timing of absorption vs reflection; variant with Boltzmann factor/surface of the hole at arrival (figs/arrival_reflection.json; read by fill_v5.py)
python net_normalisation_gw231123.py > net_normalisation/net_normalisation_gw231123.log   # Sec. VI: GW231123 with the net-energy normalisation (measured H1/L1 ASDs in code/net_normalisation; read by fill_v5.py)
python metric_choice_figure.py                                   # Fig. 4: first reflection on the hole before absorption vs on the remnant (Sec. III bracket); needs I0, IG
python run_reformed_populations.py && python gwtc_waterfall.py --figdir ../runs/V0/figs   # population scenarios (Tables IV-V, Fig. 8, Appendix table of the Barausse et al. 2023 catalogues) and the confident LVK BBHs (Fig. 9); the figs_b23all sets need all compact catalogues (python prepare_barausse23.py fetch all && python prepare_barausse23.py prepare all), otherwise their shipped outputs are kept
python convergence_table.py --runs ../runs --out ../runs/convergence_table.txt   # needs V1-V5, V7 (./run_convergence.sh) with their stage-7 and dip files
python window_sensitivity.py --runs ../runs --figdir ../runs/V0/figs   # window table + Fig. A3 (needs runs/W_*: ./run_variant.sh W_start0 --ramp-start 0, W_start10 --ramp-start 10, W_len4 --ramp-length 4, W_len16 --ramp-length 16)
python modes_survivor.py --modes ../runs/modes/NRHybSur3dq8 --ref ../runs/V0 > ../runs/modes/NRHybSur3dq8/modes_survivor.log && NUMBA_CACHE_DIR=$PWD/numba_cache python modes_factors.py && python modes_figure.py   # Sec. VII from the stored single-mode runs
# new default runs: cd code && python launch_batch.py A   (V0, GW231123, T_chi*: ~20 min on 9 cores; the pipeline solves for the progenitor), then python launch_batch.py I (I0, IG) and python launch_batch.py M (T_chi0p73, T_chi0p84 and the three transition templates T_chi0p795, T_chi0p81, T_chi0p825: about 20 min each)
# needs runs/V8_lamthr (eigenvalue test, ~15 min): ./run_variant.sh V8_lamthr --lam-omega 0.430885
# optional (~50 min): redo the single-mode runs of Sec. VII  ->  python make_modes.py --model NRHybSur3dq8 && python run_modes.py   (run_modes.py passes --progenitor-of ../runs/V0)
# LIGO = Hanford-Livingston network (echo_common.network_psds); see HOW_TO_USE.md, 'LIGO convention'.
for f in fig_filter_schematic fig1_walls_and_escape fig2_survivor_dip fig3_survivor_detectability fig4_robustness fig5_waterfall_population fig_reformed_cavity fig0_imr_echo fig_gwtc_waterfall_2G fig_metric_choice figA1_window fig1_ingoing_packet fig2_leak_and_validation figA3_threshold_spectrum fig_modes; do cp ../runs/V0/figs/$f.png ../paper/figures/; done   # figA2_psd_validation.png is shipped in paper/figures (python psd_validation.py)
python fill_v5.py --run ../runs/V0 --pre-run ../runs/I0 --gw-run ../runs/GW231123 --gw-pre-run ../runs/IG --runs ../runs --template ../paper/echo_article_v5_template.tex --out ../paper/echo_article_v5.tex
cd ../paper
# references: paper/echo_article_v5.bib (BibTeX, apsrev4-2 style of REVTeX 4.2; latexmk and tectonic run BibTeX themselves); the generated echo_article_v5.bbl is shipped for arXiv
if command -v latexmk >/dev/null; then latexmk -pdf echo_article_v5.tex; else tectonic echo_article_v5.tex; fi
