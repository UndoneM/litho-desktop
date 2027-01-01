"""Reproduce the CN114217512B six-mirror reference for a 3D viewer (mm, NumPy only).

    python -B tools/trace_mirror_reference.py --check
    python -B tools/trace_mirror_reference.py --json
    python -B tools/trace_mirror_reference.py --literal

No project imports, network or file output. Camera-independent right-handed XYZ:
mask z=0, +Z toward wafer, +Y up in Fig. 3, X across the slit. All six parent
surfaces are coaxial. Trace in propagation order, never sort by z. Positive and
negative z travel alternate. Normals face the incident half-space.

Source: https://patents.google.com/patent/CN114217512B/zh
https://patentimages.storage.googleapis.com/22/47/a5/4e0b5797698e54/CN114217512B.pdf
PDF pp. 8-9, [0060]-[0079], Tables 1, 3 and 4. See also Figs. 3-4, pp. 12-13.
Q-bfs basis: Forbes, Optics Express 18 (2010), doi:10.1364/OE.18.019700,
Eqs. (2.6)-(2.7) and Appendix A. For the denominator convention see also
https://doi.org/10.1515/aot-2019-0011 Eq. (29).

The launch, pupil sampling and footprints are estimates. No stop geometry, lens
barrels, obscuration, cut margins or mechanical datums are reconstructed. Values
outside the normalization circle are extrapolations and flagged, never clamped.
The printed coefficients do not justify nanometre-level imaging claims.
"""

import argparse
import json
from math import sqrt

import numpy as np


# Table 3: signed vertex-plane increments from mask through wafer, then radii M1..M6.
DZ = np.array([688.99, -541.85, 740.74, -161.56, 706.73, -292.87, 337.02])
Z = np.r_[0., np.cumsum(DZ)]
R = np.array([-6375.09, 1142.11, 291.75, 416.08, 373.55, 374.14])
# Table 4: rows 4th, 6th, ..., 30th correspond to Q_0, ..., Q_13, in mm.
RHO = np.array([127., 98.8, 113., 232., 53.7, 142.])
K = np.array([0., 0., -4.13e-4, -1.29e-4, -4.05e-3, 4.54e-5])
B = np.array([
    [-1.96e-1,  4.91e-3,  4.35e-1,  3.68e-1, -9.60e-2, -9.76e-2],
    [-6.80e-3,  1.56e-5, -3.18e-3, -2.99e-3,  4.34e-3,  2.97e-3],
    [-2.44e-4, -6.08e-6, -3.60e-4,  2.76e-3, -7.98e-5, -6.94e-5],
    [-4.17e-6,  3.99e-6, -3.66e-4, -4.36e-4, -2.19e-6, -4.05e-5],
    [-1.85e-6, -3.68e-6,  1.57e-4, -6.66e-4,  5.29e-6,  3.86e-5],
    [ 2.37e-6,  3.59e-6,  6.40e-4,  1.41e-4, -4.77e-6, -3.12e-5],
    [-1.17e-6, -3.50e-6,  9.04e-4,  4.95e-4,  3.35e-6,  2.45e-5],
    [ 8.81e-7,  3.22e-6,  8.49e-4,  2.21e-4, -2.22e-6, -1.82e-5],
    [-2.18e-7, -2.80e-6,  5.63e-4, -1.01e-4,  1.23e-6,  1.26e-5],
    [ 3.54e-8,  2.21e-6,  2.54e-4, -2.03e-4, -4.86e-7, -8.14e-6],
    [ 3.57e-7, -1.54e-6,  5.47e-5, -1.65e-4,  1.73e-7,  4.78e-6],
    [-2.96e-7,  9.29e-7, -1.51e-5, -8.57e-5, -5.74e-8, -2.42e-6],
    [ 2.60e-7, -4.40e-7, -1.75e-5, -2.45e-5,  3.73e-8,  9.63e-7],
    [-1.16e-7,  1.41e-7, -5.29e-6,  4.24e-8, -3.19e-8, -2.56e-7],
])
NA, MAG = 0.33, 0.25
FIELD_WIDTH, FIELD_HEIGHT = 26., 2.  # Image side, [0079], consistent with Fig. 4.
# Estimate from Fig. 4. Table 1 gives the illumination image and exit pupil.
# Assume pupil matching at the reflective mask. These are NOT a stop prescription.
MASK_Y = 138.
PUPIL_DY = -1107.79 - (-1245.78)  # 137.99
PUPIL_DZ = 4080.89 - 2729.85      # 1351.04
NAMES = ('mask', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'wafer')


def qbfs_sum(t, coeff):
    """Sum b_n Q_n(t) by recurrence, t = (r/rho)^2. Supports complex steps."""
    p0, p1 = 2., 6. - 8.*t
    q0, q1 = 1., (13. - 16.*t)/sqrt(19.)
    f0, f1, g0 = 2., sqrt(19.)/2., -0.5
    total = coeff[0] + coeff[1]*q1
    for n in range(2, len(coeff)):
        h = -n*(n-1)/(2.*f0)
        g = -(1. + g0*h)/f1
        f = sqrt(n*(n+1) + 3. - g*g - h*h)
        p = (2. - 4.*t)*p1 - p0
        q = (p - g*q1 - h*q0)/f
        total = total + coeff[n]*q
        p0, p1, q0, q1 = p1, p, q1, q
        f0, f1, g0 = f1, f, g
    return total


def sag(i, r2, literal=False):
    """Axial sag relative to vertex i (zero-based). Input is radius SQUARED."""
    t = r2 / RHO[i]**2
    cr2 = r2 / R[i]**2
    base = (r2/R[i]) / (1. + np.sqrt(1. - (1. + K[i])*cr2))
    # [0065] prints c^2 rho_max u^2, dimensionally ambiguous. Standard Q-bfs
    # uses c^2 rho_max^2 u^2 = c^2 r^2. Literal mode inserts bare mm numbers.
    den = np.sqrt(1. - (cr2/RHO[i] if literal else cr2))
    return base + t*(1. - t)*qbfs_sum(t, B[:, i])/den


def dot(a, b):
    return np.sum(a*b, axis=-1)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def surface(i, xy, literal):
    """Sag and d(sag)/d(x,y), including the vertex. No radial division."""
    # Complex-step derivative with respect to r^2, then the chain rule.
    value = sag(i, dot(xy, xy) + 1e-20j, literal)
    return value.real, xy * (2.*value.imag/1e-20)[..., None]


def trace(start, direction, literal=False, reverse=False):
    """Return points (8,N,3), segment unit vectors (7,N,3) in traversal order.

    Intersect z=Z_i+sag(x^2+y^2) with a ray parameterized by local axial
    height h. Only the Newton seed is limited to rho. A failed ray is fatal.
    """
    point = np.atleast_2d(np.asarray(start, dtype=float))
    d = unit(np.atleast_2d(np.asarray(direction, dtype=float)))
    points, directions = [point], [d]
    for i in (range(5, -1, -1) if reverse else range(6)):
        z0 = Z[i+1]
        slope = d[:, :2] / d[:, 2:3]
        xy0 = point[:, :2] + (z0-point[:, 2:3])*slope
        h = sag(i, np.minimum(dot(xy0, xy0), RHO[i]**2), literal)
        for _ in range(15):
            xy = xy0 + h[:, None]*slope
            height, grad = surface(i, xy, literal)
            residual = h - height
            if np.max(np.abs(residual)) < 1e-11:
                break
            h -= residual / (1. - dot(grad, slope))
        else:
            raise ArithmeticError(f'M{i+1}: ray/surface solve failed')
        hit = np.column_stack((xy, z0+h))
        if not np.all(dot(hit-point, d) > 0.):
            raise ArithmeticError(f'M{i+1}: non-forward intersection')
        n = unit(np.column_stack((-grad, np.ones(len(grad)))))
        d = unit(d - 2.*dot(d, n)[:, None]*n)
        point = hit
        points.append(point)
        directions.append(d)
    distance = ((0. if reverse else Z[-1]) - point[:, 2])/d[:, 2]
    if not np.all(distance > 0.):
        raise ArithmeticError('End plane behind ray')
    points.append(point + distance[:, None]*d)
    return np.stack(points), np.stack(directions)


def field_rays(grid, pupil_fraction=1.):
    """Estimated annular field and a ring in *direction cosines* at each point.

    Reproduce the prior estimate: centre of the fan aims toward (0,0,1351.04).
    This uses 138 rather than 137.99 at the central field, a 0.01 mm rounding
    difference from the separate Table 1 reference ray. The circular offset
    NA*MAG is a first-order mask-side pupil model, not a solved physical stop.
    """
    nx, ny, nphi = grid
    x, offset, phi = (v.ravel() for v in np.meshgrid(
        np.linspace(-FIELD_WIDTH/2, FIELD_WIDTH/2, nx),
        np.linspace(-FIELD_HEIGHT/2, FIELD_HEIGHT/2, ny),
        np.arange(nphi)*(2.*np.pi/nphi), indexing='ij'))
    y = np.sqrt((MASK_Y*MAG)**2 - x*x) + offset
    xy = np.column_stack((x, y))/MAG
    dxy = -xy / np.sqrt(PUPIL_DZ**2 + dot(xy, xy))[:, None]
    dxy += NA*MAG*pupil_fraction*np.column_stack((np.cos(phi), np.sin(phi)))
    return (np.column_stack((xy, np.zeros(len(x)))),
            np.column_stack((dxy, np.sqrt(1. - dot(dxy, dxy)))))


def footprint(i, hits, incoming, literal):
    """Full axis-aligned XY widths, not semiaxes, arc lengths or mirror blanks.

    Lift the projected bounding-box midpoint onto the parent surface. For a
    local mesh, also give orthographic tangent-plane bounds about that point.
    The bounds can be asymmetric. Columns (u, v, n) form a right-handed basis.
    """
    xy = hits[:, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    mid = (hi+lo)/2.
    height, grad = surface(i, mid, literal)
    center = np.r_[mid, Z[i+1]+height]
    n = unit(np.r_[-grad, 1.])
    if dot(n, incoming) > 0.:
        n = -n
    u = unit(np.array([1., 0., grad[0]]))
    v = np.cross(n, u)
    local = (hits-center) @ np.column_stack((u, v))
    radii = np.linalg.norm(xy, axis=1)
    return dict(center_xyz_mm=center, xy_min_mm=lo, xy_max_mm=hi, span_xy_mm=hi-lo,
                center_normal=n, tangent_u=u, tangent_v=v,
                uv_min_mm=local.min(axis=0), uv_max_mm=local.max(axis=0),
                max_radius_mm=radii.max(), beyond_rho_count=int((radii > RHO[i]).sum()))


def verify_surfaces(literal):
    """Independent low-order Q identity and real finite differences of sag."""
    t = np.linspace(0., 1., 129)
    q2 = sqrt(2./95.)*(29. - 4.*t*(25. - 19.*t))
    q_error = np.max(np.abs(qbfs_sum(t, [0., 0., 1.])-q2))
    max_error = 0.
    step = 1e-4  # mm
    for i, rho in enumerate(RHO):
        xy = rho*np.array([[0., 0.], [.2, .1], [.42, .84], [.8, -.5], [0., 1.]])
        _, grad = surface(i, xy, literal)
        for axis, offset in enumerate(step*np.eye(2)):
            plus = sag(i, dot(xy+offset, xy+offset), literal)
            minus = sag(i, dot(xy-offset, xy-offset), literal)
            delta = (plus-minus)/(2.*step) - grad[:, axis]
            max_error = max(max_error, np.max(np.abs(delta)))
    if not (q_error < 2e-14 and max_error < 1e-8):
        raise ArithmeticError('Q-bfs recurrence or surface gradient check failed')
    return dict(q2_max_error=q_error, max_slope_difference=max_error)


def verify(points, dirs, literal):
    """Numerical self-consistency, not an accuracy bound for the prescription."""
    back, back_d = trace(points[-1], -dirs[-1], literal, reverse=True)
    errors = dict(round_trip_xyz_mm=np.max(np.abs(back[::-1]-points)),
                  round_trip_direction=np.max(np.abs(back_d[::-1]+dirs)),
                  segment_direction=np.max(np.abs(unit(np.diff(points, axis=0))-dirs)))
    dz, reflection = [], []
    for i, p in enumerate(points[1:-1]):
        xy = p[:, :2]
        height, grad = surface(i, xy, literal)
        dz.append(np.max(np.abs(p[:, 2]-Z[i+1]-height)))
        # A specular ray has identical tangential components on both sides.
        jump = dirs[i+1]-dirs[i]
        reflection.append(np.max(np.abs(jump[:, :2]+jump[:, 2:3]*grad)))
    errors.update(surface_z_mm=max(dz), tangential_jump=max(reflection))
    for name, value in errors.items():
        limit = 1e-7 if name.endswith('_mm') else 1e-9
        if not np.isfinite(value) or value > limit:
            raise ArithmeticError(f'{name} = {value} exceeds {limit}')
    return errors


GRID = (31, 3, 128)
FINE = (61, 5, 256)


def build_reference(literal=False, check=False):
    """Return one JSON-compatible report. Data are computed, never fitted to hits."""
    p, d = trace([0., MASK_Y, 0.], [0., -PUPIL_DY, PUPIL_DZ], literal)
    chief_checks = verify(p, d, literal)
    p, d = p[:, 0], d[:, 0]
    rays, directions = trace(*field_rays(GRID), literal)
    mirrors = []
    for i in range(6):
        incoming, outgoing = d[i:i+2]
        normal = unit(outgoing-incoming)
        mirrors.append(dict(
            name=NAMES[i+1], vertex_z_mm=Z[i+1], radius_mm=R[i], rho_mm=RHO[i],
            k=K[i], b_mm=B[:, i], hit_xyz_mm=p[i+1], d_in=incoming, d_out=outgoing,
            hit_normal=normal, incidence_deg=np.degrees(np.arccos(-dot(normal, incoming))),
            estimated_footprint=footprint(i, rays[i+1], incoming, literal)))
    miss = np.linalg.norm(rays[-1, :, :2]-MAG*rays[0, :, :2], axis=1)
    report = dict(
        source='CN114217512B Tables 1, 3, 4 (pp. 8-9), Figs. 3-4 (pp. 12-13)',
        frame='XYZ mm, mask z=0, +Z toward wafer, +Y up in Fig. 3, +X across slit',
        prescription=dict(signed_dz_mm=DZ, vertex_z_mm=Z, image_na=NA, magnification=MAG,
                          image_field_mm=[FIELD_WIDTH, FIELD_HEIGHT]),
        assumptions=dict(qbfs_denominator='sqrt(1-c^2*rho*u^2)' if literal else 'sqrt(1-c^2*r^2)',
                         mask_y_mm=MASK_Y, table1_dy_dz_mm=[PUPIL_DY, PUPIL_DZ],
                         field_grid_x_y_phi=GRID, rim_ray_count=rays.shape[1],
                         pupil='Direction-cosine circle of radius NA*MAG about aim at (0,0,pupil_dz)',
                         limits='Unclipped sampled envelope. Extrapolations retained. No mechanical edges or clearance test.'),
        reference_ray=dict(order=NAMES, xyz_mm=p, unit_directions=d,
                           segment_lengths_mm=np.linalg.norm(np.diff(p, axis=0), axis=1),
                           launch_yz_deg=np.degrees(np.arctan2(d[0, 1], d[0, 2])),
                           exit_yz_mrad=1000.*np.arctan2(d[-1, 1], d[-1, 2]),
                           wafer_y_minus_ideal_mm=p[-1, 1]-MAG*MASK_Y),
        mirrors=mirrors, max_rim_miss_from_linear_image_mm=miss.max(),
        chief_numerics=chief_checks)
    if check:
        # Nested refinement of the field and pupil rim. Probe the interior too.
        checks = verify(rays, directions, literal)
        checks.update(verify_surfaces(literal))
        fine, _ = trace(*field_rays(FINE), literal)
        inner, _ = trace(*field_rays(GRID, 0.5), literal)
        changes = []
        for i, row in enumerate(mirrors):
            old = row['estimated_footprint']
            hits = np.concatenate((fine[i+1], inner[i+1]))
            new = footprint(i, hits, d[i], literal)
            changes.append(dict(name=row['name'],
                                delta_center_xyz_mm=new['center_xyz_mm']-old['center_xyz_mm'],
                                delta_span_xy_mm=new['span_xy_mm']-old['span_xy_mm']))
        report['checks'] = dict(rim_numerics=checks, fine_rim_grid=FINE,
                                extra_half_radius_grid=GRID, refinement=changes)
    return json_ready(report)


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(v) for key, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def print_report(report):
    ray = report['reference_ray']
    assumptions = report['assumptions']
    print(report['source'])
    print(report['frame'])
    print('Table 3 signed dz (mm):', report['prescription']['signed_dz_mm'])
    print('Q-bfs correction denominator:', assumptions['qbfs_denominator'])
    print('Estimated reference ray from Table 1 pupil match and Fig. 4 field height')
    print('Travel order   X/mm       Y/mm        Z/mm          outgoing unit vector (X,Y,Z)')
    for j, (name, point) in enumerate(zip(ray['order'], ray['xyz_mm'])):
        direction = '' if j == len(ray['unit_directions']) else '  '.join(f'{x:+.8f}' for x in ray['unit_directions'][j])
        print(f'{name:>8}  {point[0]:8.3f} {point[1]:11.5f} {point[2]:12.5f}     {direction}')
    print(f"Launch {ray['launch_yz_deg']:+.6f} deg, exit {ray['exit_yz_mrad']:+.6f} mrad "
          f"(from +Z toward +Y), wafer Y - 0.25*mask Y = {ray['wafer_y_minus_ideal_mm']:+.6f} mm")
    print(f"Estimated footprint, {GRID} (field X, field Y, pupil azimuth), "
          f"{assumptions['rim_ray_count']} rim rays")
    print(assumptions['pupil'])
    print('Vertex Z from Table 3. Center = XY bounds midpoint lifted to sag. Full XY spans.')
    print('      vertex Z    center X   center Y   center Z     span X    span Y    r_max      rho  #>rho')
    for row in report['mirrors']:
        fp = row['estimated_footprint']
        values = [row['vertex_z_mm'], *fp['center_xyz_mm'], *fp['span_xy_mm'],
                  fp['max_radius_mm'], row['rho_mm']]
        print(row['name'], ' '.join(f'{x:10.3f}' for x in values), f"{fp['beyond_rho_count']:5d}")
    print(assumptions['limits'])
    print('Max sampled rim departure from 0.25*mask XY (mm):',
          f"{report['max_rim_miss_from_linear_image_mm']:.6f}")
    print(f"Chief max round-trip coordinate residual (mm): {report['chief_numerics']['round_trip_xyz_mm']:.3g}")
    if 'checks' in report:
        checks = report['checks']
        print('Rim and surface residuals:', ', '.join(f'{k}={v:.3g}' for k, v in checks['rim_numerics'].items()))
        print(f'Refinement to {FINE} plus half-radius ring, change in full X,Y spans (mm)')
        for row in checks['refinement']:
            x, y = row['delta_span_xy_mm']
            print(f"  {row['name']}  {x:+.6f}  {y:+.6f}")
        print('Numerics and sampling changes do not bound physical model error.')


def main():
    parser = argparse.ArgumentParser(description='CN114217512B six-mirror reference, mm. Stdout only.')
    parser.add_argument('--json', action='store_true', help='include normals, local frames and extrema as JSON')
    parser.add_argument('--check', action='store_true', help='reverse all rim rays and refine sampling')
    parser.add_argument('--literal', action='store_true', help='sensitivity test using [0065] as printed')
    args = parser.parse_args()
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        report = build_reference(literal=args.literal, check=args.check)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print_report(report)


if __name__ == '__main__':
    main()
