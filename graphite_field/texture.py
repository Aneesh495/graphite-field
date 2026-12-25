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
