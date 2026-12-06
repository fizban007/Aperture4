"""Reduce the additive proper-volume tiles from the KS multirate driver.

Usage: python3 analyze_ks_octaves.py path/to/disk-output --output result-prefix
Outputs are a global time series, a radial profile at each time, and seam
bands sampled on precisely the same radial bins in both clock layouts.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def read_tiles(files, nr, nt):
    result = np.zeros(((nt + 7) // 8, (nr + 3) // 4, 44))
    for filename in files:
        with filename.open("rb") as stream:
            begin, width, height, columns = np.fromfile(stream, np.int32, 4)
            tile = np.fromfile(stream, np.float64).reshape(height, width, columns)
            result[:, begin:begin + width, :] += tile
    if not np.all(np.isfinite(result)) or np.any(result[..., 0] <= 0):
        raise ValueError("nonfinite moment or missing field tile")
    return result


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan),
                     where=np.asarray(b) != 0)


def moments(data):
    # Common mass-current frame; m_e=1/8, m_i=1. All input moments
    # already include a proper volume. Pressure uses the spatial trace.
    electron, ion = data[..., 16:30], data[..., 30:44]
    current = electron[..., :4] / 8 + ion[..., :4]
    norm = np.sqrt(np.maximum(0., current[..., 0]**2 -
                               (current[..., 1:]**2).sum(axis=-1)))
    cov = current / np.where(norm > 0, norm, 1.)[..., None]
    cov[..., 0] *= -1
    def species(table, mass):
        density = -np.sum(cov * table[..., :4], axis=-1)
        energy = np.zeros_like(density)
        col = 4
        for a in range(4):
            for b in range(a, 4):
                energy += (1 if a == b else 2) * cov[..., a] * cov[..., b] * table[..., col]
                col += 1
        trace = -table[..., 4] + table[..., 8] + table[..., 11] + table[..., 13]
        return density, mass * (trace + energy) / 3
    ne, pe = species(electron, .125)
    ni, pi = species(ion, 1.)
    return ne, ni, pe, pi, -cov[..., 0], cov[..., 1:]


def reduce_tiles(d, nr, nt):
    x = np.arange(d.shape[1])
    edges = np.exp(4.5 * np.minimum(4 * np.arange(len(x)+1), nr) / nr)
    radius = np.sqrt(edges[:-1] * edges[1:])
    theta = np.pi * np.minimum(8 * np.arange(d.shape[0]) + 4, nt) / nt
    disk_lat = np.abs(theta - .5*np.pi) <= .6
    disk = disk_lat[:, None] & ((radius > 6.2) & (radius < 40))[None, :]
    vol = d[..., 0]
    ne, ni, pe, pi, gamma, u = moments(d)
    pressure = pe + pi
    # Tetrad E and B are bin averages. Only this inferred fluid magnetic
    # pressure mixes bin means. Ubp, Ubphi, stress use native-cell products.
    b = d[..., 4:7] / vol[..., None]
    e = d[..., 7:10] / vol[..., None]
    v = u / np.where(gamma > 0., gamma, 1.)[..., None]
    bfluid2 = gamma**2 * (np.sum((b - np.cross(v,e))**2,axis=-1) -
                           np.sum(v*b,axis=-1)**2)
    bfluidp = vol * bfluid2 * .5
    horizon = np.searchsorted(edges, 1 + np.sqrt(1-.99**2)) - 1
    eq = np.argmin(np.abs(theta - np.pi/2))
    strong = disk & (pressure > 0) & (bfluidp > 0) & (d[...,1]+d[...,2] > .01*np.max((d[...,1]+d[...,2])[disk]/vol[disk])*vol)
    ptotal = pressure[disk].sum()
    field = (d[...,1] + d[...,2])[disk].sum()
    series = dict(U_Bp=d[...,1][disk].sum(), U_Bphi=d[...,2][disk].sum(),
                  Mdot_H=d[:,horizon,15].sum()/np.diff(edges)[horizon],
                  Phi_H=d[...,14].sum(), alpha_M=d[...,3][disk].sum()/ptotal,
                  beta_FIDO=ratio(ptotal,field), beta_fluid=ratio(ptotal,bfluidp[disk].sum()),
                  beta_fluid_min=ratio(pressure,bfluidp)[strong].min() if strong.any() else np.nan,
                  Ti_Te=ratio(ratio(pi[disk].sum(),ni[disk].sum()),
                              ratio(pe[disk].sum(),ne[disk].sum())),
                  G_rms=np.sqrt(d[...,10].sum()/vol.sum()),
                  divB_rms=np.sqrt(d[...,11].sum()/vol.sum()))
    def radial(q):
        return q[disk_lat].sum(axis=0)
    mass = ne*.125 + ni
    den = ratio(radial(mass),radial(vol))
    te = ratio(radial(pe),radial(ne))
    ti = ratio(radial(pi),radial(ni))
    profiles = dict(r=radius, mass_density=den, Te=te, Ti=ti, Ti_Te=ratio(ti,te),
                    Bp_energy_density=ratio(radial(d[...,1]),radial(vol)),
                    Bphi_energy_density=ratio(radial(d[...,2]),radial(vol)),
                    G_rms=np.sqrt(d[...,10].sum(axis=0)/vol.sum(axis=0)),
                    divB_rms=np.sqrt(d[...,11].sum(axis=0)/vol.sum(axis=0)),
                    rho_rms=np.sqrt(d[...,12].sum(axis=0)/vol.sum(axis=0)),
                    Mdot=d[...,15].sum(axis=0)/np.diff(edges),
                    beta_eq=ratio(pressure[eq],bfluidp[eq]))
    return series, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--nr",type=int,default=2048)
    parser.add_argument("--nt",type=int,default=1536)
    parser.add_argument("--macro-dt",type=float,default=.01)
    parser.add_argument("--ranks",type=int,default=16)
    args = parser.parse_args()
    paths = sorted(args.directory.glob("disk.0.p*"),key=lambda p:int(p.suffix[2:]))
    if not paths:
        raise SystemExit("No profiles")
    with args.output.with_suffix(".csv").open("w") as ts, args.output.with_suffix(".profiles.csv").open("w") as rp:
        sw = pw = None
        for path in paths:
            step=int(path.suffix[2:])
            files=[args.directory/("disk.%d.p%d"%(rank,step)) for rank in range(args.ranks)]
            series, profiles = reduce_tiles(read_tiles(files,args.nr,args.nt),args.nr,args.nt)
            if sw is None:
                sw = csv.writer(ts)
                sw.writerow(["time"] + list(series))
                pw = csv.writer(rp)
                pw.writerow(["time"] + list(profiles))
            sw.writerow([step*args.macro_dt]+list(series.values()))
            pw.writerows([step*args.macro_dt,*row] for row in zip(*profiles.values()))
            ts.flush()
            rp.flush()


if __name__ == "__main__":
    main()
