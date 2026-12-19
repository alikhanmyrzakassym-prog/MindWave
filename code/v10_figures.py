"""Figures for MindWave V10. Usage: python v10_figures.py <summary_dir> <fig_dir>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

S, F = Path(sys.argv[1]), Path(sys.argv[2]); F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'LDA': '#257de0', 'SVM': '#f47230', 'TSLR': '#00b894'}
MARK = {'LDA': 'o', 'SVM': 's', 'TSLR': '^'}
NAME = {'LDA': 'CSP-LDA', 'SVM': 'CSP-SVM', 'TSLR': 'TS-LR'}
summ = pd.read_csv(S / 'summary.csv'); refs = pd.read_csv(S / 'references.csv'); counts = pd.read_csv(S / 'counts.csv')
part = pd.read_csv(S / 'participant_metrics.csv'); rc = pd.read_csv(S / 'risk_coverage.csv')
NP = dict(zip(counts.unit, counts.participants))
LABEL = {'transfer': 'Single\nrun', 'grouped2': 'Grouped\n2-fold', 'mixed2': 'Mixed\n2-fold',
         'kfold5': '5-fold\nOOF', 'fm5': 'Fold-\nmatched'}
TITLE = {'PhysioNet|within': 'PhysioNet', 'Graz|within': 'Graz', 'Lee2019|within': 'Lee2019',
         'Graz|cross': 'Graz, session T to E', 'Lee2019|cross': 'Lee2019, day 1 to day 2'}


def style(ax):
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT2, length=2.5)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#999999'); ax.spines[s].set_linewidth(0.7)


def ref_line(ax, unit, target=0.4, x0=-0.45):
    r = refs[(refs.unit == unit) & (refs.target == target)].iid_pooled.iloc[0]
    ax.axhline(r, color=TEXT2, lw=1.1, ls=(0, (5, 3)), zorder=1)
    ax.text(x0, r - 0.6, f'Sampling-only floor {r:.1f} pp', color=TEXT2, fontsize=6.8, va='top', ha='left')


def arm_panel(ax, unit, arms, target=0.4, ymax=40, legend=False):
    x = np.arange(len(arms))
    for j, m in enumerate(('LDA', 'SVM', 'TSLR')):
        g = summ[(summ.unit == unit) & (summ.model == m) & (summ.target == target)].set_index('arm').reindex(arms)
        off = (j - 1) * 0.2
        ax.errorbar(x + off, g.abs_error, yerr=[g.abs_error - g.lo, g.hi - g.abs_error], fmt=MARK[m], color=COL[m],
                    ms=4.6, lw=1.3, capsize=0, mec='white', mew=0.6, zorder=3, label=NAME[m])
    ref_line(ax, unit, target)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in arms], color=TEXT)
    ax.set_xlim(-0.55, len(arms) - 0.45); ax.set_ylim(0, ymax)
    ax.set_title(f'{TITLE[unit]} (n = {NP[unit]})', loc='left', color=TEXT, fontweight='bold')
    style(ax)
    if legend:
        ax.legend(frameon=False, loc='upper right', handletextpad=0.3, borderaxespad=0.2)


# ---------- Figure 1: schematic of the calibration designs ----------
def fig1():
    fig, ax = plt.subplots(figsize=(6.9, 3.5))
    ax.set_xlim(0, 12.2); ax.set_ylim(0.15, 5.75); ax.axis('off')
    TR, SC, TE = '#cfe1f7', '#ffffff', '#e8e8e8'

    def box(x0, x1, y, fc, hatch=None, label=None, h=0.46):
        ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, fc=fc, ec='#555555', lw=0.7, hatch=hatch))
        if label:
            ax.text((x0 + x1) / 2, y, label, ha='center', va='center', fontsize=7, color=TEXT)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=0.8, color='#555555'))

    def note(x, y, t, **kw):
        ax.text(x, y, t, fontsize=6.6, color=TEXT2, va='center', **kw)

    ax.text(0.05, 5.2, 'Data', fontsize=7.5, color=TEXT, fontweight='bold', va='center')
    box(2.6, 3.8, 5.2, TR, label='run A'); box(3.85, 5.05, 5.2, TR, label='run B'); box(6.4, 7.8, 5.2, TE, label='later run C')
    arrow(5.1, 5.2, 6.35, 5.2)
    ax.text(5.72, 5.47, 'final model fitted on A+B', ha='center', va='bottom', fontsize=6.4, color=TEXT2)
    # legend in the header row
    box(8.35, 8.7, 5.42, TR, h=0.26); note(8.8, 5.42, 'training trials')
    box(8.35, 8.7, 5.0, SC, hatch='////', h=0.26); note(8.8, 5.0, 'held out and scored')
    box(10.45, 10.8, 5.42, TE, h=0.26); note(10.9, 5.42, 'test block')
    rows = [(4.25, 'Single-run transfer'), (3.3, 'Grouped 2-fold'), (2.3, 'Stratified k-fold'), (1.15, 'Fold-matched rule')]
    for y, t in rows:
        ax.text(0.05, y, t, fontsize=6.9, color=TEXT, va='center', fontweight='bold')
    box(2.6, 3.8, 4.25, TR, label='fit'); box(3.85, 5.05, 4.25, SC, hatch='////', label='score')
    note(5.35, 4.25, 'one inner model sees 50%; its scores on B set the cutoff')
    box(2.6, 3.8, 3.48, TR, label='fit', h=0.34); box(3.85, 5.05, 3.48, SC, hatch='////', label='score', h=0.34)
    box(2.6, 3.8, 3.1, SC, hatch='////', label='score', h=0.34); box(3.85, 5.05, 3.1, TR, label='fit', h=0.34)
    note(5.35, 3.3, 'two inner models, each sees 50%; their scores are pooled')
    edges = np.linspace(2.6, 5.05, 6)
    for i in range(5):
        box(edges[i] + 0.02, edges[i + 1] - 0.02, 2.3, SC if i == 1 else TR, hatch='////' if i == 1 else None)
    note(5.35, 2.3, 'A+B shuffled into k folds (here 5), every fold held out once;')
    note(5.35, 1.98, 'each inner model sees (k − 1)/k, and the OOF scores set the cutoff')
    for i in range(5):
        box(edges[i] + 0.02, edges[i + 1] - 0.02, 1.15, SC if i == 1 else TR, hatch='////' if i == 1 else None)
    box(6.4, 7.8, 1.15, TE, label='test trial')
    arrow(5.1, 1.15, 6.35, 1.15)
    ax.text(5.72, 1.4, 'same inner model', ha='center', fontsize=6.3, color=TEXT2)
    note(8.05, 1.15, 'accepted when its rank among the')
    note(8.05, 0.85, 'OOF scores of the same inner models')
    note(8.05, 0.55, 'reaches the target; the command')
    note(8.05, 0.25, 'comes from the final model')
    fig.savefig(F / 'fig1_designs.png', bbox_inches='tight'); plt.close(fig)


# ---------- Figure 2: within-session results at 40% ----------
def fig2(units=('PhysioNet|within', 'Graz|within', 'Lee2019|within'), name='fig2_main.png', ymax=40):
    arms = ['transfer', 'grouped2', 'mixed2', 'kfold5', 'fm5']
    fig, axes = plt.subplots(1, len(units), figsize=(6.9, 2.6), sharey=True)
    for i, (ax, u) in enumerate(zip(np.atleast_1d(axes), units)):
        arm_panel(ax, u, arms, ymax=ymax, legend=(i == len(units) - 1))
        ax.tick_params(axis='x', labelsize=6.3)
    np.atleast_1d(axes)[0].set_ylabel('Absolute coverage error (pp)', color=TEXT2)
    fig.tight_layout(w_pad=0.8); fig.savefig(F / name, bbox_inches='tight'); plt.close(fig)


# ---------- Figure 3: bias by design, and training share versus fold count ----------
DS_COL = {'PhysioNet|within': '#6a4ce2', 'Graz|within': '#008a17', 'Lee2019|within': '#f2a600'}
DS_MARK = {'PhysioNet|within': 'o', 'Graz|within': 's', 'Lee2019|within': '^'}
DS_NAME = {'PhysioNet|within': 'PhysioNet', 'Graz|within': 'Graz', 'Lee2019|within': 'Lee2019'}


def fig3():
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.9))
    arms = ['transfer', 'grouped2', 'kfold2', 'kfold5', 'kfold10']
    lab = ['Single-run\ntransfer', 'Grouped\n2-fold', '2-fold', '5-fold', '10-fold']
    x = np.arange(len(arms))
    for ax, m, letter in zip([axes[0, 0], axes[0, 1], axes[1, 0]], ('LDA', 'SVM', 'TSLR'), 'abc'):
        ends = {}
        for un in DS_COL:
            g = summ[(summ.unit == un) & (summ.model == m) & (summ.target == 0.4)].set_index('arm').reindex(arms)
            ax.plot(x, g.bias, '-', marker=DS_MARK[un], color=DS_COL[un], ms=4.2, lw=1.4, mec='white', mew=0.6, zorder=3)
            ends[un] = g.bias.iloc[-1]
        order = sorted(ends, key=ends.get, reverse=True)
        ys = [ends[k] for k in order]
        gap = 0.07 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        for i in range(1, len(ys)):
            ys[i] = min(ys[i], ys[i - 1] - gap)
        for k, yv in zip(order, ys):
            ax.text(x[-1] + 0.15, yv, DS_NAME[k], fontsize=6.6, color=TEXT, va='center')
        ax.axhline(0, color=TEXT2, lw=1.0, ls=(0, (5, 3)))
        ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.6, color=TEXT); ax.set_xlim(-0.3, len(arms) + 0.55)
        ax.set_ylabel('Coverage − target (pp)', color=TEXT2)
        ax.set_title(f'{letter}  {NAME[m]}: signed bias at 40%', loc='left', color=TEXT, fontweight='bold')
        style(ax)
    axes[0, 0].text(-0.25, -1.5, 'below zero: too strict', fontsize=6.4, color=TEXT2, va='top')
    axes[0, 1].text(-0.25, 6.5, 'above zero: too lenient', fontsize=6.4, color=TEXT2, va='bottom')
    b = axes[1, 1]
    share = {'kfold2': 50, 'kfold3': 66.7, 'kfold5': 80, 'kfold10': 90}
    for un in DS_COL:
        g = summ[(summ.unit == un) & (summ.model == 'LDA') & (summ.target == 0.4)].set_index('arm')
        xs = [share[k] for k in share]; ys = [g.loc[k, 'abs_error'] for k in share]
        b.plot(xs, ys, '-', marker=DS_MARK[un], color=DS_COL[un], ms=4.2, lw=1.4, mec='white', mew=0.6, zorder=3)
        b.plot([50], [g.loc['k5s50', 'abs_error']], 'D', mfc='white', mec=DS_COL[un], mew=1.4, ms=5.2, zorder=4)
        b.text(91.5, ys[-1], DS_NAME[un], color=TEXT, fontsize=6.6, va='center')
    b.plot([], [], 'o-', color='#999999', ms=4, label='k folds (k = 2, 3, 5, 10)')
    b.plot([], [], 'D', mfc='white', mec='#777777', mew=1.4, ms=5, label='5 folds, 50% share')
    b.set_xticks([50, 66.7, 80, 90]); b.set_xticklabels(['50%', '67%', '80%', '90%'], color=TEXT)
    b.set_xlim(45, 100); b.set_xlabel('Share of A+B seen by each inner model', color=TEXT2)
    b.set_ylabel('Absolute coverage error (pp)', color=TEXT2)
    b.set_title('d  CSP-LDA: training share or fold count?', loc='left', color=TEXT, fontweight='bold')
    b.legend(frameon=False, loc='upper right', fontsize=6.4, handletextpad=0.4); style(b)
    fig.tight_layout(h_pad=1.4, w_pad=1.2); fig.savefig(F / 'fig3_mechanism.png', bbox_inches='tight'); plt.close(fig)


# ---------- Figure 4: cross-session ----------
def fig4():
    fig2(units=('Graz|cross', 'Lee2019|cross'), name='fig4_cross.png', ymax=40)


# ---------- Figure 5: coverage against accuracy among accepted commands ----------
def fig5():
    units = ('PhysioNet|within', 'Graz|within', 'Lee2019|within')
    arms = ['transfer', 'grouped2', 'mixed2', 'kfold5', 'fm5']
    mk = {'transfer': 'v', 'grouped2': '<', 'mixed2': '>', 'kfold5': 'o', 'fm5': 'D'}
    nm = {'transfer': 'single run', 'grouped2': 'grouped 2-fold', 'mixed2': 'mixed 2-fold', 'kfold5': '5-fold OOF', 'fm5': 'fold-matched'}
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), sharey=True)
    for i, (ax, u) in enumerate(zip(axes, units)):
        r = rc[(rc.unit == u) & (rc.model == 'LDA')].iloc[0]
        cx = [40, 60, 80, 100]; cy = [r.acc_top40, r.acc_top60, r.acc_top80, r.acc_all]
        ax.plot(cx, cy, '-', color='#9a9a9a', lw=1.3, zorder=2, label='final model, exact cut')
        g = summ[(summ.unit == u) & (summ.model == 'LDA') & (summ.target == 0.4)].set_index('arm').reindex(arms)
        ax.axvline(40, color=TEXT2, lw=0.9, ls=(0, (5, 3)))
        for a_ in arms:
            ax.plot(g.loc[a_, 'coverage'], g.loc[a_, 'accepted_accuracy'], mk[a_], color=COL['LDA'], ms=5, mec='white', mew=0.6,
                    zorder=3, label=nm[a_])
        ax.set_xlim(0, 105); ax.set_xlabel('Realised coverage (%)', color=TEXT2)
        ax.set_title(f'{TITLE[u]} (n = {NP[u]})', loc='left', color=TEXT, fontweight='bold'); style(ax)
        if i == 2:
            ax.legend(frameon=False, loc='upper right', fontsize=6.2, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.3)
    axes[0].set_ylabel('Accuracy among accepted (%)', color=TEXT2)
    axes[0].text(41.5, axes[0].get_ylim()[0] + 0.6, 'target 40%', fontsize=6.3, color=TEXT2)
    fig.tight_layout(w_pad=0.8); fig.savefig(F / 'fig5_tradeoff.png', bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4(); fig5()
    print('figures saved to', F)
