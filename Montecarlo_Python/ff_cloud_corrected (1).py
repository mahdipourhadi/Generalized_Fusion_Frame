r"""
V-A: RS cloud experiment under the CORRECTED reliability model (paper Secs. III-IV).
Physical degradation: attenuated measurement E U^T x + n; renormalized observation z per (14)+(52)   (signal attenuated; sensor noise nominal, mean mu_n, cov C_n)
Renormalized on support: z = E^{-1} y = U^T x + E^{-1} n, so
  noise mean  mu_e = E^{-1} mu_n,   covariance C_{n,e} = E^{-1} C_n E^{-T}   (Eq. 52)
Proposed estimator: Eq. (70) with C_{n,e} and mean compensation; near-zero cloud pixels
handled by the IV-C floor rule e_l = max(e_min, e_l), e_min = 0.05.
Conventional baseline: drop cloud pixels (binary), white zero-mean assumption (as before).
Outputs: fig6_cloud_nmse.png, fig7_cloud_qualitative.png + printed numbers.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 12345
EMIN = 0.05

def spatial_cov(H, W, ell, var=1.0):
    ys, xs = np.mgrid[0:H, 0:W]
    c = np.stack([ys.ravel(), xs.ravel()], 1).astype(float)
    d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    return var * np.exp(-d2 / (2 * ell ** 2))

def cloud_mask(H, W, frac, rng, ell=None):
    ell = ell or H / 4.0
    Cf = spatial_cov(H, W, ell) + 1e-6 * np.eye(H * W)
    f = np.linalg.cholesky(Cf) @ rng.standard_normal(H * W)
    thr = np.quantile(f, 1 - frac); cl = f > thr
    e = np.ones(H * W)
    d = (f - thr); d = d / (d[cl].max() + 1e-9) if cl.any() else d
    e[cl] = np.clip(0.2 * (1 - d[cl]), 0, 0.2)
    return e

def rs_setup(H, W, N, sn2, bias_scale, rng):
    M = H * W
    Cx = spatial_cov(H, W, ell=H / 3.0) + 1e-6 * np.eye(M)
    U = np.hstack([np.eye(M)] * N)
    Rsp = spatial_cov(H, W, ell=H / 5.0); blk = sn2 * (0.9 * Rsp + 0.1 * np.eye(H * W))  # correlated atmosphere + white sensor floor
    Cn = np.zeros((N * M, N * M))
    for i in range(N):
        Cn[i*M:(i+1)*M, i*M:(i+1)*M] = blk
    mu = np.concatenate([bias_scale * (0.5 + rng.random()) * np.ones(M) for _ in range(N)])
    return M, Cx, U, Cn, mu

def proposed_gain(Cx, U, e, Cn):
    """Estimator (70) after renormalization: gain acting on z = y/e_f (support floor applied)."""
    ef = np.maximum(e, EMIN)
    Cne = (Cn / ef[:, None]) / ef[None, :]                    # E^{-1} C_n E^{-T}  (52)
    A = U.T @ Cx @ U + Cne
    return np.linalg.solve(A.T, (Cx @ U).T).T, ef             # W = Cx U A^{-1}

def conventional_gain(Cx, U, e, Cn):
    eb = (e >= 0.5).astype(float)
    Iw = (np.trace(Cn) / len(e)) * np.eye(len(e))
    inner = eb[:, None] * (U.T @ Cx @ U + Iw) * eb[None, :]
    return ((Cx @ U) * eb[None, :]) @ np.linalg.pinv(inner)

def run():
    H = W = 16; N = 4; sn2 = 0.1; bias = 0.4
    db = lambda v: 10 * np.log10(v)
    fracs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]; Pc = []; Bc = []
    for fr in fracs:
        aP = []; aB = []
        for mseed in range(4):
            rng = np.random.default_rng(500 + int(fr * 100) + mseed)
            M, Cx, U, Cn, mu = rs_setup(H, W, N, sn2, bias, rng)
            e = np.concatenate([cloud_mask(H, W, fr, rng) for _ in range(N)])
            Wp, ef = proposed_gain(Cx, U, e, Cn)
            Wb = conventional_gain(Cx, U, e, Cn)
            Lc = np.linalg.cholesky(Cx + 1e-9 * np.eye(M))
            Ln = np.linalg.cholesky(Cn + 1e-9 * np.eye(N * M))
            T = 1500
            X = Lc @ rng.standard_normal((M, T))
            Nz = mu[:, None] + Ln @ rng.standard_normal((N * M, T))
            Z_att = e[:, None] * (U.T @ X) + Nz                # attenuated measurement (III-A)
            Z = Z_att / ef[:, None]                            # renormalized observation z (model (14) with (52))
            mu_e = mu / ef
            sg = np.sum(X ** 2)
            aP.append(np.sum((X - Wp @ (Z - mu_e[:, None])) ** 2) / sg)
            aB.append(np.sum((X - Wb @ Z_att) ** 2) / sg)
        Pc.append(db(np.mean(aP))); Bc.append(db(np.mean(aB)))
        print(f"frac={fr:.1f}  proposed={Pc[-1]:6.2f} dB   conventional={Bc[-1]:6.2f} dB   gap={Bc[-1]-Pc[-1]:5.2f} dB")

    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot(fracs, Pc, 'o-', label='Proposed (soft cloud + colored), Eq. (70)')
    ax.plot(fracs, Bc, 's--', color='0.5', label='Conventional (drop cloud + white)')
    ax.set(xlabel='Cloud fraction', ylabel='NMSE (dB)', title='RS cloud experiment (image-patch subspaces)')
    ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig('/mnt/user-data/outputs/fig6_cloud_nmse.png', dpi=200)

    # qualitative panel at fraction 0.4
    rng = np.random.default_rng(2024)
    M, Cx, U, Cn, mu = rs_setup(H, W, N, sn2, bias, rng)
    e = np.concatenate([cloud_mask(H, W, 0.4, rng) for _ in range(N)])
    Wp, ef = proposed_gain(Cx, U, e, Cn); Wb = conventional_gain(Cx, U, e, Cn)
    x = np.linalg.cholesky(Cx + 1e-9*np.eye(M)) @ rng.standard_normal(M)
    nz = mu + np.linalg.cholesky(Cn + 1e-9*np.eye(N*M)) @ rng.standard_normal(N*M)
    z_att = e * (U.T @ x) + nz
    xP = Wp @ (z_att/ef - mu/ef); xB = Wb @ z_att
    img = lambda v: v.reshape(H, W); vmin, vmax = x.min(), x.max()
    nP = db(np.sum((x-xP)**2)/np.sum(x**2)); nB = db(np.sum((x-xB)**2)/np.sum(x**2))
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.9))
    for a, (t, im) in zip(axs, [('True scene x', img(x)), ('Cloudy image 1', img(z_att[:M])),
                                ('Cloudy image 2', img(z_att[M:2*M])), ('Proposed recon.', img(xP)),
                                ('Conventional recon.', img(xB))]):
        a.imshow(im, vmin=vmin, vmax=vmax, cmap='gray'); a.set_title(t, fontsize=9); a.axis('off')
    fig.suptitle(f'RS cloud reconstruction (fraction 0.4): proposed {nP:.1f} dB vs conventional {nB:.1f} dB', fontsize=10)
    fig.tight_layout(); fig.savefig('/mnt/user-data/outputs/fig7_cloud_qualitative.png', dpi=200)
    print(f"panel: proposed {nP:.2f} dB vs conventional {nB:.2f} dB")

if __name__ == "__main__":
    run()
