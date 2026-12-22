"""Closed forms used in the paper. All logs are natural.
State: y = sum_{a} phi(a,x_a) + w,  phi iid N(0, s2 I_d), w ~ N(0, (N s2/rho) I_d); rho = state SNR (inf allowed)."""
import numpy as np
from scipy.stats import norm, chi
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
_gx, _gw = np.polynomial.hermite_e.hermegauss(80); _gw = _gw/_gw.sum()

def mf_accuracy(d, N, V, rho):
    """Exact success probability of the matched filter (Theorem 3)."""
    k = 1/(N*(1 + (0 if np.isinf(rho) else 1/rho)))
    q = (np.arange(400) + .5)/400
    r = chi.ppf(q, d)[:, None]
    t = np.sqrt(k)*r + np.sqrt(max(1-k, 0))*_gx[None]
    return float((np.exp((V-1)*norm.logcdf(t))*_gw).sum(1).mean())

def n_lin(d, V, rho):  return d/(2*np.log(V))*(1 if np.isinf(rho) else rho/(1+rho))
def n_ch(d, V, rho, eps=0.0):
    """Largest N allowed by the converse (Theorem 1) at average error eps."""
    h = 0 if eps in (0, 1) else -eps*np.log(eps)-(1-eps)*np.log(1-eps)
    den = np.log(V) - h - eps*np.log(V-1)
    return np.inf if np.isinf(rho) else d*np.log1p(rho)/(2*den)

def fano_accuracy(d, N, V, rho):
    """Upper bound on average accuracy from the converse."""
    if np.isinf(rho): return 1.0
    c = d*np.log1p(rho)/(2*N)
    if c >= np.log(V): return 1.0
    f = lambda e: np.log(V) - c - (-e*np.log(e)-(1-e)*np.log(1-e)) - e*np.log(V-1)
    return 1 - brentq(f, 1e-12, 1-1/V)

def union_bound(d, N, V, rho):
    """Achievability (Theorem 2): expected block error of the joint ML decoder over random codebooks."""
    t = np.arange(1, N+1)
    lb = gammaln(N+1)-gammaln(t+1)-gammaln(N-t+1) + t*np.log(V-1) - d/2*np.log1p(t*rho/(2*N))
    return float(min(1, np.exp(min(0, logsumexp(lb)))))
