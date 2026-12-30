"""Mass-conserving spatial-frequency diagnostic for grayscale image pairs."""
import numpy as np


def _scaled_radial_mass(image):
    """Return spectrum in normalized contrast units and the input scale."""
    raw = np.asarray(image)
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim != 2 or not all(a.shape) or not np.all(np.isfinite(a)):
        raise ValueError("expected a finite nonempty grayscale image")
    ny, nx = a.shape
    # Subtract a common anchor first to preserve even tiny representable
    # contrasts around a large offset. If opposite extremes overflow the
    # difference, scale the original values before centering instead.
    # Integral grayscale arrays may have adjacent levels beyond binary64's
    # exact integer range. Anchor in exact integer arithmetic before conversion,
    # just as the centered registration metric does; differences remain finite.
    if raw.dtype.kind in "iu" and (np.any(raw > 2**53) or
            (raw.dtype.kind == "i" and np.any(raw < -(2**53)))):
        shifted = (raw.astype(object) - int(raw.flat[0])).astype(np.float64)
    else:
        with np.errstate(over="ignore"):
            shifted = a - a.flat[0]
    if np.isfinite(shifted).all():
        scale = float(np.max(np.abs(shifted)))
        normalized = shifted / scale if scale else shifted
    else:
        scale = float(np.max(np.abs(a)))
        normalized = a / scale
    power = abs(np.fft.fft2(normalized - normalized.mean(), norm="forward"))**2
    ky, kx = np.fft.fftfreq(ny), np.fft.fftfreq(nx)
    shells = np.floor(np.hypot(ky[:, None], kx[None, :])*max(ny, nx)+.5).astype(np.intp)
    return np.bincount(shells.ravel(), weights=power.ravel()), scale


def radial_power_mass(image):
    """Sum centered image spectral power over full radial shells.

    Frequency is cycles per pixel, bin spacing 1/max(height,width). Shell
    mass reconstructs variance, including rectangular Nyquist corners.
    """
    mass, scale = _scaled_radial_mass(image)
    with np.errstate(over="ignore", under="ignore"):
        result = (np.sqrt(mass) * scale)**2
    if not np.isfinite(result).all():
        raise ValueError("radial power is not representable")
    return result


def texture_spectrum_tv(a, b):
    """Total variation of normalized shell masses, ignoring brightness/contrast.

    Both constant images have zero separation, while one constant image and
    one textured image have separation one. This phase-blind diagnostic is
    not a visual quality or semantic similarity score.
    """
    if np.shape(a) != np.shape(b):
        raise ValueError("texture comparison requires equal image shapes")
    # TV is dimensionless: normalize shell distributions before restoring
    # physical contrast units, which may overflow or underflow.
    p, _ = _scaled_radial_mass(a)
    q, _ = _scaled_radial_mass(b)
    sp, sq = p.sum(), q.sum()
    if sp == 0 or sq == 0:
        return float(sp != sq)
    return float(np.clip(.5*np.abs(p/sp-q/sq).sum(), 0, 1))


def _centered_unit(image):
    """Center before scaling, retaining represented contrasts at high offsets."""
    x = np.asarray(image)
    if x.dtype.kind in "iu" and (np.any(x > 2**53) or
            (x.dtype.kind == "i" and np.any(x < -(2**53)))):
        # Subtract in exact integer arithmetic when binary64 conversion
        # would merge adjacent values. Only convert the residuals.
        residual = (x.astype(object) - int(x.flat[0])).astype(np.float64)
    else:
        x = x.astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            residual = x - x.flat[0]
        if not np.isfinite(residual).all():
            # Opposite finite extremes can have an unrepresentable difference.
            # Scale the original values in that case, then center.
            scale = float(np.max(np.abs(x)))
            residual = x / scale if scale else x
    scale = float(np.max(np.abs(residual)))
    if not scale:
        return None
    normalized = residual / scale
    normalized = normalized - normalized.mean()
    norm = np.linalg.norm(normalized)
    return normalized / norm if norm else None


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

    a,b = _centered_unit(a), _centered_unit(b)
    if a is None or b is None:
        return None
    correlations = np.fft.ifft2(np.fft.fft2(a)*np.fft.fft2(b).conj()).real
    peak = float(correlations.max())
    peaks = np.argwhere(np.isclose(correlations,peak,atol=1e-12,rtol=0))
    return {"unshifted_correlation": float(np.clip(correlations[0,0],-1,1)),
            "best_correlation": float(np.clip(peak,-1,1)),
            "equivalent_peak_count": len(peaks),
            "shift_yx": [int(v) for v in peaks[0]] if len(peaks)==1 else None}


def linear_texture_registration(reference, candidate, *, max_shift, min_overlap=.5):
    """Search nonperiodic offsets of the candidate with supported Pearson peaks.

    Only in-domain pairs enter each correlation. Require at least three
    pixels and the requested fraction of the original image area. A unique
    best shift is returned only if the peak does not tie within 1e-12;
    constant overlaps are uninformative. This bounded direct search is
    descriptive, not a statistical significance or semantic fidelity test.
    """
    a,b = np.asarray(reference),np.asarray(candidate)
    if (a.shape != b.shape or a.ndim != 2 or not all(a.shape)
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected equal finite nonempty real grayscale images")
    if (not isinstance(max_shift,(tuple,list)) or len(max_shift)!=2
            or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer))
                   or not 0<=v<n for v,n in zip(max_shift,a.shape))):
        raise ValueError("max_shift must be two in-domain nonnegative integers")
    if not isinstance(min_overlap,(int,float,np.integer,np.floating)) or not 0<min_overlap<=1:
        raise ValueError("min_overlap must be in (0,1]")
    minimum=max(3,int(np.ceil(min_overlap*a.size)))
    h,w=a.shape
    def unit(x):
        return _centered_unit(x.ravel())
    records=[]
    for dy in range(-max_shift[0],max_shift[0]+1):
        for dx in range(-max_shift[1],max_shift[1]+1):
            count=(h-abs(dy))*(w-abs(dx))
            if count<minimum: continue
            x=unit(a[max(dy,0):min(h,h+dy),max(dx,0):min(w,w+dx)])
            y=unit(b[max(-dy,0):min(h,h-dy),max(-dx,0):min(w,w-dx)])
            if x is not None and y is not None:
                records.append((float(np.clip(x@y,-1,1)),dy,dx,count))
    if not records: return None
    peak=max(r[0] for r in records)
    ties=[r for r in records if abs(r[0]-peak)<=1e-12]
    return {"best_correlation":peak,
            "shift_yx":[ties[0][1],ties[0][2]] if len(ties)==1 else None,
            "paired_pixels":ties[0][3] if len(ties)==1 else None,
            "equivalent_peak_count":len(ties),
            "evaluated_offsets":len(records),
            "minimum_paired_pixels":minimum}


def texture_contrast_response(reference, candidate):
    """Fit signed contrast transfer, separating brightness bias and residual.

    A negative gain means inverted contrast, even if large shared brightness
    makes raw relative error small. Fit is descriptive, not semantic fidelity.
    Constant reference has no identifiable gain; return null for both ratios.
    """
    a, b = np.asarray(reference), np.asarray(candidate)
    if (a.shape != b.shape or a.ndim != 2 or not all(a.shape)
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected equal finite nonempty real grayscale images")
    a, b = a.astype(np.float64), b.astype(np.float64)
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b)))) or 1.0
    if not np.isfinite(scale):
        raise ValueError("image magnitude is not representable")
    a, b = a / scale, b / scale
    bias = float((b.mean() - a.mean()) * scale)
    x, y = (a - a.mean()).ravel(), (b - b.mean()).ravel()
    norm = float(np.linalg.norm(x))
    if not np.isfinite(bias):
        raise ValueError("brightness bias is not representable")
    if norm == 0 or np.all(a == a.flat[0]):
        return {"mean_bias": bias, "contrast_gain": None, "unexplained_relative_rms": None}
    unit = x / norm
    gain = float(unit @ y / norm)
    unexplained = float(np.linalg.norm(y - (unit @ y) * unit) / norm)
    if not np.isfinite([gain, unexplained]).all():
        raise ValueError("contrast response is not representable")
    return {"mean_bias": bias, "contrast_gain": gain, "unexplained_relative_rms": unexplained}
