# Paste into the notebook after the RG loop (uses G_all). Saves figures/degree_distribution_0_4.png
import numpy as np, matplotlib.pyplot as plt
levels = range(5)
deg = [np.array([d for _, d in G_all[l].degree()]) for l in levels]
bins = np.logspace(0, np.log10(max(d.max() for d in deg)), 40)
c = bins[:-1] * np.sqrt(bins[1] / bins[0])
plt.figure(figsize=(4.6, 3.2))
for l, d in zip(levels, deg):
    h, _ = np.histogram(d, bins=bins, density=True); m = h > 0
    plt.loglog(c[m], h[m], 'o-', ms=3, lw=1, label=rf'$\ell={l}$')
plt.xlabel('degree $k$'); plt.ylabel('$P(k)$'); plt.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig('degree_distribution_0_4.png', dpi=220)
