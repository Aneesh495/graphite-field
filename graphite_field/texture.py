"""Mass-conserving spatial-frequency diagnostic for grayscale image pairs."""
import numpy as np


def radial_power_mass(image):
    """Sum centered image spectral power over full radial shells.

    Frequency is cycles per pixel, bin spacing 1/max(height,width). Shell
    mass reconstructs variance, including rectangular Nyquist corners.
    """
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2 or not all(a.shape) or not np.all(np.isfinite(a)):
        raise ValueError("expected a finite nonempty grayscale image")
    ny, nx = a.shape
    power = abs(np.fft.fft2(a - a.mean(), norm="forward"))**2
    ky, kx = np.fft.fftfreq(ny), np.fft.fftfreq(nx)
    shells = np.floor(np.hypot(ky[:, None], kx[None, :])*max(ny, nx)+.5).astype(np.intp)
    return np.bincount(shells.ravel(), weights=power.ravel())


def texture_spectrum_tv(a, b):
    """Total variation of normalized shell masses, ignoring brightness/contrast.

    Both constant images have zero separation, while one constant image and
    one textured image have separation one. This phase-blind diagnostic is
    not a visual quality or semantic similarity score.
    """
    if np.shape(a) != np.shape(b):
        raise ValueError("texture comparison requires equal image shapes")
    p, q = radial_power_mass(a), radial_power_mass(b)
    sp, sq = p.sum(), q.sum()
    if sp == 0 or sq == 0:
        return float(sp != sq)
    return float(np.clip(.5*np.abs(p/sp-q/sq).sum(), 0, 1))


def periodic_texture_registration(reference, candidate):
    """Compare centered texture correlation before/after a cyclic 2D shift.

    Returns None for constant images (correlation is undefined). The shift
    uses nonnegative row/column offsets applied to the candidate; it is
    None when multiple peaks tie within 1e-12. Correlation is not a semantic
    fidelity score and cyclic wrapping is diagnostic, not edit alignment.
    """
    a,b = np.asarray(reference),np.asarray(candidate)
    if (a.shape != b.shape or a.ndim != 2 or not all(a.shape)
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected equal finite nonempty real grayscale images")

    def normalized(x):
        x = x.astype(np.float64)
        scale = np.max(np.abs(x))
        if scale == 0 or np.all(x == x.flat[0]):
            return None
        x = x / scale
        x = x - x.mean()
        norm = np.linalg.norm(x)
        return x/norm if norm else None

    a,b = normalized(a),normalized(b)
    if a is None or b is None:
        return None
    correlations = np.fft.ifft2(np.fft.fft2(a)*np.fft.fft2(b).conj()).real
    peak = float(correlations.max())
    peaks = np.argwhere(np.isclose(correlations,peak,atol=1e-12,rtol=0))
    return {"unshifted_correlation": float(np.clip(correlations[0,0],-1,1)),
            "best_correlation": float(np.clip(peak,-1,1)),
            "equivalent_peak_count": len(peaks),
            "shift_yx": [int(v) for v in peaks[0]] if len(peaks)==1 else None}
